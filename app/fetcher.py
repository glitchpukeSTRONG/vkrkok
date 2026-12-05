"""Ограниченный GET публичных страниц. Проверенный IP используется для соединения."""

import ipaddress
import re
import socket
import threading
import time
from dataclasses import dataclass
from queue import Empty, Queue
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import certifi
import urllib3
from protego import Protego

AGENT = "EduAudit/1.0"
MAX_BODY = 2 * 1024 * 1024
REDIRECTS = {301, 302, 303, 307, 308}
DNS_SLOTS = threading.BoundedSemaphore(4)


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


def resolve(url, remaining):
    parts = urlsplit(url)
    host = parts.hostname
    if host in {"localhost", "metadata.google.internal"} or host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise FetchError("Адрес заблокирован", "Служебное имя", url)
    if not DNS_SLOTS.acquire(timeout=min(remaining, 3)):
        raise FetchError("Таймаут", "Ожидание DNS", url)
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

    threading.Thread(target=lookup, daemon=True).start()
    try:
        addrs = result.get(timeout=min(remaining, 4))
    except Empty as exc:
        raise FetchError("Таймаут", "Нет ответа DNS", url) from exc
    if isinstance(addrs, Exception) or not addrs:
        raise FetchError("Недоступно", "Не удалось разрешить имя", url)
    ips = [a[4][0] for a in addrs]
    if not all(public_ip(ip) for ip in ips):
        raise FetchError("Адрес заблокирован", "DNS содержит непубличный адрес", url)
    return ips[0]


def budget(deadline, stop, url):
    if stop.is_set():
        raise FetchError("Остановлено", "Проверка остановлена", url)
    left = deadline - time.monotonic()
    if left <= 0:
        raise FetchError("Таймаут", "Истекло время проверки", url)
    return left


@dataclass
class Reply:
    url: str
    status: int
    headers: dict
    body: bytes


def get_once(url, limit, deadline, stop):
    parts = urlsplit(url)
    ip = resolve(url, budget(deadline, stop, url))
    # Числовой узел предотвращает повторный поиск имени при подключении.
    # Host, SNI и проверка сертификата относятся к исходному имени.
    if parts.scheme == "https":
        pool = urllib3.HTTPSConnectionPool(
            ip,
            port=443,
            server_hostname=parts.hostname,
            assert_hostname=parts.hostname,
            cert_reqs="CERT_REQUIRED",
            ca_certs=certifi.where(),
        )
    else:
        pool = urllib3.HTTPConnectionPool(ip, port=80)
    left = budget(deadline, stop, url)
    status = None
    try:
        with pool.urlopen(
            "GET",
            urlunsplit(("", "", parts.path, parts.query, "")),
            headers={
                "Host": parts.netloc,
                "User-Agent": AGENT,
                "Accept-Encoding": "identity",
            },
            timeout=urllib3.Timeout(connect=min(left, 4), read=min(left, 5)),
            redirect=False,
            retries=False,
            preload_content=False,
            decode_content=False,
        ) as response:
            status = response.status
            headers = {k.lower(): v for k, v in response.headers.items()}
            body = bytearray()
            if 200 <= status < 300:
                if headers.get("content-encoding", "identity").lower() != "identity":
                    raise FetchError(
                        "Неподдерживаемый формат",
                        "Сервер прислал сжатый ответ",
                        url,
                        status,
                    )
                if (
                    headers.get("content-length", "").isdecimal()
                    and int(headers["content-length"]) > limit
                ):
                    raise FetchError(
                        "Слишком большой ответ", "Превышен лимит загрузки", url, status
                    )
                while len(body) <= limit:
                    budget(deadline, stop, url)
                    block = response.read1(
                        min(65536, limit + 1 - len(body)), decode_content=False
                    )
                    if not block:
                        break
                    body.extend(block)
                if len(body) > limit:
                    raise FetchError(
                        "Слишком большой ответ", "Превышен лимит загрузки", url, status
                    )
            return Reply(url, status, headers, bytes(body))
    except urllib3.exceptions.TimeoutError as exc:
        raise FetchError(
            "Таймаут", "Нет ответа в отведённое время", url, status
        ) from exc
    except (urllib3.exceptions.HTTPError, OSError, ValueError) as exc:
        raise FetchError("Недоступно", str(exc), url, status) from exc
    finally:
        pool.close()


def redirected(reply):
    path = reply.headers.get("location")
    if not path:
        raise FetchError(
            "Ошибка перехода", "Отсутствует Location", reply.url, reply.status
        )
    return canonical(urljoin(reply.url, path))


class Fetcher:
    def __init__(self, transport=get_once):
        self.transport = transport
        self.rules = {}
        self.next_request = {}
        self.guard = threading.Lock()
        self.locks = {}

    def robots(self, origin, deadline, stop):
        url = origin + "/robots.txt"
        for _ in range(5):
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

    def fetch(self, value, stop):
        url = canonical(value)
        seen = set()
        deadline = time.monotonic() + 25
        for _ in range(5):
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
            r = self.transport(url, MAX_BODY, deadline, stop)
            if r.status not in REDIRECTS:
                return r
            url = redirected(r)
        raise FetchError("Ошибка перехода", "Превышен предел четырёх редиректов", url)
