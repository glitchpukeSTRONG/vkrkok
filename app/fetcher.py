"""Ограниченный GET публичных страниц. Проверенный IP используется для соединения."""

import asyncio
import ipaddress
import re
import socket
import threading
import time
from contextlib import suppress
from dataclasses import dataclass
from queue import Empty, Queue
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import httpcore
from protego import Protego

AGENT = "EduAudit/1.0"
MAX_BODY = 2 * 1024 * 1024
REDIRECTS = {301, 302, 303, 307, 308}
DNS_SLOTS = threading.BoundedSemaphore(4)
CANCEL_INTERVAL = 0.05


class FetchError(Exception):
    def __init__(self, outcome, message, url="", status=None):
        super().__init__(message)
        self.outcome, self.url, self.status = outcome, url, status


def canonical(value):
    value = value.strip()
    try:
        if len(value) > 4096 or re.search(r"[\s\\\x00-\x1f\x7f]", value):
            raise ValueError
        parts = urlsplit(value)
        if (
            parts.scheme not in ("http", "https")
            or not parts.hostname
            or parts.username is not None
        ):
            raise ValueError
        port = 443 if parts.scheme == "https" else 80
        if parts.port is not None and parts.port != port:
            raise ValueError
        host = parts.hostname.rstrip(".").encode("idna").decode("ascii").lower()
        if not host or "%" in host:
            raise ValueError
        if ":" in host:
            host = f"[{ipaddress.IPv6Address(host)}]"
        elif not all(
            re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
            for label in host.split(".")
        ):
            raise ValueError
        path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
        query = quote(parts.query, safe="=&%/:@!$'()*+,;?-._~")
        return urlunsplit((parts.scheme, host, path, query, ""))
    except (ValueError, UnicodeError) as exc:
        raise FetchError(
            "Ошибка адреса",
            "Нужен HTTP(S) URL с обычным портом без учётных данных",
            value,
        ) from exc


def public_ip(addr):
    ip = ipaddress.ip_address(addr)
    if not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if (
            ip.ipv4_mapped
            or ip.sixtofour
            or ip.teredo
            or ip not in ipaddress.ip_network("2000::/3")
        ):
            return False
    return addr != "168.63.129.16"


def resolve(url, deadline, stop):
    parts = urlsplit(url)
    host = parts.hostname
    if host in {"localhost", "metadata.google.internal"} or host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise FetchError("Адрес заблокирован", "Служебное имя", url)
    slot_deadline = min(deadline, time.monotonic() + 3)
    while True:
        left = budget(slot_deadline, stop, url, timeout_message="Ожидание DNS")
        if DNS_SLOTS.acquire(timeout=min(left, CANCEL_INTERVAL)):
            break
    result = Queue(maxsize=1)

    def lookup():
        try:
            result.put(
                socket.getaddrinfo(
                    host,
                    443 if parts.scheme == "https" else 80,
                    type=socket.SOCK_STREAM,
                )
            )
        except OSError as exc:
            result.put(exc)
        finally:
            DNS_SLOTS.release()

    try:
        budget(deadline, stop, url)
        threading.Thread(target=lookup, daemon=True).start()
    except (FetchError, RuntimeError):
        DNS_SLOTS.release()
        raise
    dns_deadline = min(deadline, time.monotonic() + 4)
    while True:
        left = budget(dns_deadline, stop, url, timeout_message="Нет ответа DNS")
        try:
            addrs = result.get(timeout=min(left, CANCEL_INTERVAL))
            break
        except Empty:
            continue
    budget(dns_deadline, stop, url, timeout_message="Нет ответа DNS")
    if isinstance(addrs, Exception) or not addrs:
        raise FetchError("Недоступно", "Не удалось разрешить имя", url)
    ips = [a[4][0] for a in addrs]
    if not all(public_ip(ip) for ip in ips):
        raise FetchError("Адрес заблокирован", "DNS содержит непубличный адрес", url)
    return ips[0]


def budget(deadline, stop, url, status=None, *, timeout_message="Истекло время проверки"):
    if stop.is_set():
        raise FetchError("Остановлено", "Проверка остановлена", url, status)
    left = deadline - time.monotonic()
    if left <= 0:
        raise FetchError("Таймаут", timeout_message, url, status)
    return left


@dataclass
class Reply:
    url: str
    status: int
    headers: dict
    body: bytes


class PinnedBackend(httpcore.AnyIOBackend):
    """Оставляет исходное имя в HTTP и TLS, соединяясь с проверенным IP."""

    def __init__(self, host, port, address):
        self.host = host
        self.port = port
        self.address = address
        self.stream = None

    async def connect_tcp(self, host, port, **kwargs):
        if (host, port) != (self.host, self.port):
            raise httpcore.ConnectError("Адрес соединения отличается от проверенного")
        self.stream = await super().connect_tcp(self.address, port, **kwargs)
        return self.stream

    async def aclose(self):
        # При отмене внутри рукопожатия TLS пул ещё не владеет TCP-потоком.
        if self.stream is not None:
            await self.stream.aclose()


async def cancel_on_stop(stop, operation):
    while not stop.is_set():
        await asyncio.sleep(CANCEL_INTERVAL)
    operation.cancel()


async def read_reply(response, url, limit):
    status = response.status
    headers = {}
    for key, value in response.headers:
        name = key.decode("ascii").lower()
        text = value.decode("latin-1")
        headers[name] = f"{headers[name]}, {text}" if name in headers else text
    if not 200 <= status < 300:
        return Reply(url, status, headers, b"")
    if headers.get("content-encoding", "identity").lower() != "identity":
        raise FetchError(
            "Неподдерживаемый формат", "Сервер прислал сжатый ответ", url, status
        )
    length = headers.get("content-length", "")
    if length.isdecimal() and int(length) > limit:
        raise FetchError("Слишком большой ответ", "Превышен лимит загрузки", url, status)
    body = bytearray()
    async for block in response.aiter_stream():
        if len(body) + len(block) > limit:
            raise FetchError("Слишком большой ответ", "Превышен лимит загрузки", url, status)
        body.extend(block)
    return Reply(url, status, headers, bytes(body))


async def get_connected(url, limit, deadline, stop, backend):
    status = None
    left = budget(deadline, stop, url)
    cancellation = asyncio.create_task(cancel_on_stop(stop, asyncio.current_task()))
    try:
        async with asyncio.timeout(left), httpcore.AsyncConnectionPool(
            network_backend=backend, max_keepalive_connections=0, retries=0
        ) as pool:
            async with pool.stream(
                "GET",
                url,
                headers={"User-Agent": AGENT, "Accept-Encoding": "identity"},
                extensions={"timeout": {"connect": min(left, 4), "read": min(left, 5)}},
            ) as response:
                status = response.status
                budget(deadline, stop, url, status)
                reply = await read_reply(response, url, limit)
                budget(deadline, stop, url, status)
                return reply
    except asyncio.CancelledError:
        budget(deadline, stop, url, status)
        raise
    except (httpcore.TimeoutException, TimeoutError) as exc:
        budget(deadline, stop, url, status)
        raise FetchError(
            "Таймаут", "Нет ответа в отведённое время", url, status
        ) from exc
    except (httpcore.NetworkError, httpcore.ProtocolError, OSError, ValueError) as exc:
        budget(deadline, stop, url, status)
        raise FetchError("Недоступно", str(exc), url, status) from exc
    finally:
        cancellation.cancel()
        with suppress(asyncio.CancelledError):
            await cancellation
        with suppress(httpcore.NetworkError, OSError):
            await backend.aclose()


def get_once(url, limit, deadline, stop):
    parts = urlsplit(url)
    ip = resolve(url, deadline, stop)
    backend = PinnedBackend(parts.hostname, 443 if parts.scheme == "https" else 80, ip)
    return asyncio.run(get_connected(url, limit, deadline, stop, backend))


def redirected(reply):
    path = reply.headers.get("location")
    if not path:
        raise FetchError(
            "Ошибка перехода", "Отсутствует Location", reply.url, reply.status
        )
    try:
        return canonical(urljoin(reply.url, path))
    except (ValueError, FetchError) as exc:
        raise FetchError(
            "Ошибка перехода", "Location содержит недопустимый адрес", reply.url, reply.status
        ) from exc


class Fetcher:
    def __init__(self, transport=get_once, *, allowed_origins=None):
        self.transport = transport
        self.allowed_origins = allowed_origins
        self.rules = {}
        self.next_request = {}
        self.guard = threading.Lock()
        self.locks = {}

    def check_origin(self, url):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if (self.allowed_origins is not None
                and origin not in self.allowed_origins):
            raise FetchError(
                "Адрес заблокирован",
                "Переход за пределы разрешённого HTTPS-источника",
                url,
            )

    def robots(self, origin, deadline, stop):
        url = origin + "/robots.txt"
        for _ in range(5):
            self.check_origin(url)
            r = self.transport(url, 512 * 1024, deadline, stop)
            if r.status in REDIRECTS:
                url = redirected(r)
                continue
            if r.status in (404, 410):
                return Protego.parse("")
            if r.status != 200:
                raise FetchError(
                    "Ограничение robots.txt", f"robots.txt вернул HTTP {r.status}", url
                )
            return Protego.parse(r.body.decode("utf-8-sig", errors="replace"))
        raise FetchError(
            "Ограничение robots.txt", "Слишком много переходов robots.txt", url
        )

    def permitted(self, url, deadline, stop):
        parts = urlsplit(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        with self.guard:
            lock = self.locks.setdefault(origin, threading.Lock())
        while not lock.acquire(timeout=0.1):
            budget(deadline, stop, url)
        try:
            if origin not in self.rules:
                self.rules[origin] = self.robots(origin, deadline, stop)
            rules = self.rules[origin]
            if not rules.can_fetch(url, AGENT):
                raise FetchError(
                    "Ограничение robots.txt", "Путь закрыт для EduAudit", url
                )
            interval = max(0.5, rules.crawl_delay(AGENT) or 0)
            rate = rules.request_rate(AGENT)
            if rate:
                interval = max(interval, rate.seconds / max(1, rate.requests))
            wait = self.next_request.get(origin, 0) - time.monotonic()
            if wait > 0:
                stop.wait(min(wait, budget(deadline, stop, url)))
            budget(deadline, stop, url)
            self.next_request[origin] = time.monotonic() + interval
        finally:
            lock.release()

    def fetch(self, value, stop, *, limit=MAX_BODY, timeout=25,
              https_only=False):
        url = canonical(value)
        seen = set()
        deadline = time.monotonic() + timeout
        for _ in range(5):
            self.check_origin(url)
            if https_only and urlsplit(url).scheme != "https":
                raise FetchError("Адрес заблокирован", "Требуется HTTPS", url)
            if url in seen:
                raise FetchError("Ошибка перехода", "Циклический редирект", url)
            seen.add(url)
            try:
                self.permitted(url, deadline, stop)
            except FetchError as exc:
                # Статус служебного запроса не является HTTP-статусом страницы.
                raise FetchError(
                    exc.outcome, f"Проверка robots.txt: {exc}", url
                ) from exc
            r = self.transport(url, limit, deadline, stop)
            if r.status not in REDIRECTS:
                return r
            url = redirected(r)
        raise FetchError("Ошибка перехода", "Превышен предел четырёх редиректов", url)
