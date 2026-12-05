import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from threading import Event
from time import monotonic

import pytest

from app import fetcher
from app.audit import audit_one


class Body:
    def __init__(self, chunks, headers):
        self.chunks = chunks
        self.headers = [(key.encode(), value.encode()) for key, value in headers.items()]
        self.status = 200
        self.read_calls = 0

    async def aiter_stream(self):
        for block in self.chunks:
            self.read_calls += 1
            yield block


@pytest.mark.parametrize(
    "chunks,headers,outcome,reads",
    [
        ([b"abc", b"d"], {}, "Слишком большой ответ", 2),
        ([], {"Content-Length": "9999"}, "Слишком большой ответ", 0),
        ([], {"Content-Encoding": "gzip"}, "Неподдерживаемый формат", 0),
        ([b"abc"], {}, None, 1),
    ],
)
def test_response_budget(monkeypatch, chunks, headers, outcome, reads):
    body = Body(chunks, headers)

    class Pool:
        def __init__(self, *_, **__):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            pass

        @asynccontextmanager
        async def stream(self, *_, **__):
            yield body

    monkeypatch.setattr(fetcher, "resolve", lambda *args: "1.1.1.1")
    monkeypatch.setattr(fetcher.httpcore, "AsyncConnectionPool", Pool)
    args = ("http://example.org/", 3, monotonic() + 2, Event())
    if outcome is None:
        assert fetcher.get_once(*args).body == b"abc"
    else:
        with pytest.raises(fetcher.FetchError) as caught:
            fetcher.get_once(*args)
        assert caught.value.outcome == outcome
    assert body.read_calls == reads


def test_cancel_pending_dns(monkeypatch):
    resolving, release, stop = Event(), Event(), Event()

    def lookup(*_args, **_kwargs):
        resolving.set()
        release.wait(2)
        return [(2, 1, 6, "", ("1.1.1.1", 443))]

    monkeypatch.setattr(fetcher.socket, "getaddrinfo", lookup)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(fetcher.resolve, "https://example.org/", monotonic() + 4, stop)
        try:
            assert resolving.wait(1)
            stop.set()
            with pytest.raises(fetcher.FetchError) as caught:
                future.result(timeout=1)
            assert caught.value.outcome == "Остановлено"
        finally:
            release.set()


@pytest.mark.parametrize("phase,status", [("tls", None), ("headers", None), ("body", 200)])
@pytest.mark.parametrize("cancelled", [True, False])
def test_interrupt_network_read(monkeypatch, phase, status, cancelled):
    reading, closed, stop = Event(), Event(), Event()

    async def stalled_read():
        reading.set()
        return await asyncio.Future()

    class Stream(fetcher.httpcore.AsyncNetworkStream):
        sent_headers = False

        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            return await stalled_read()

        async def write(self, buffer, timeout=None):
            pass

        async def read(self, max_bytes, timeout=None):
            if status and not self.sent_headers:
                self.sent_headers = True
                return b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n"
            return await stalled_read()

        async def aclose(self):
            closed.set()

    async def connect(*_args, **_kwargs):
        return Stream()

    monkeypatch.setattr(fetcher, "resolve", lambda *args: "1.1.1.1")
    monkeypatch.setattr(fetcher.httpcore.AnyIOBackend, "connect_tcp", connect)
    with ThreadPoolExecutor(max_workers=1) as pool:
        deadline = monotonic() + (4 if cancelled else 0.5)
        url = "https://example.org/" if phase == "tls" else "http://example.org/"
        future = pool.submit(fetcher.get_once, url, 16, deadline, stop)
        assert reading.wait(1)
        if cancelled:
            stop.set()
        with pytest.raises(fetcher.FetchError) as caught:
            future.result(timeout=1)
    assert caught.value.outcome == ("Остановлено" if cancelled else "Таймаут")
    assert caught.value.status == status
    assert closed.is_set()


@pytest.mark.parametrize("location", ["", "/start"])
def test_redirect_error(location):
    def transport(url, *_):
        if url.endswith("/robots.txt"):
            return fetcher.Reply(url, 404, {}, b"")
        return fetcher.Reply(url, 302, {"location": location}, b"")

    row = audit_one(
        1, "https://example.org/start", fetcher.Fetcher(transport), None, Event()
    )
    assert row.outcome == "Ошибка перехода"
    assert row.probability is None


def test_redirect_budget():
    calls = []

    def transport(url, *_):
        if url.endswith("/robots.txt"):
            return fetcher.Reply(url, 404, {}, b"")
        calls.append(url)
        return fetcher.Reply(
            url, 307, {"location": f"https://ex{len(calls)}.org/start"}, b""
        )

    row = audit_one(
        1, "https://example.org/start", fetcher.Fetcher(transport), None, Event()
    )
    assert row.outcome == "Ошибка перехода" and len(calls) == 5


def test_robots_failure_is_not_page_status():
    def unavailable(url, *_):
        assert url.endswith("/robots.txt")
        return fetcher.Reply(url, 503, {}, b"")

    row = audit_one(
        1, "https://example.org/x", fetcher.Fetcher(unavailable), None, Event()
    )
    assert row.http is None and "503" in row.error and row.probability is None
