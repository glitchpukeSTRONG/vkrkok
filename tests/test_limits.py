from threading import Event
from time import monotonic

import pytest

from app import fetcher
from app.audit import audit_one


class Body:
    def __init__(self, chunks, headers):
        self.chunks, self.headers, self.status = iter(chunks), headers, 200
        self.read_calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read1(self, count, **_):
        self.read_calls += 1
        block = next(self.chunks, b"")
        assert len(block) <= count
        return block


@pytest.mark.parametrize(
    "chunks,headers,outcome,reads",
    [
        ([b"abc", b"d"], {}, "Слишком большой ответ", 2),
        ([], {"Content-Length": "9999"}, "Слишком большой ответ", 0),
        ([], {"Content-Encoding": "gzip"}, "Неподдерживаемый формат", 0),
        ([b"abc"], {}, None, 2),
    ],
)
def test_response_budget(monkeypatch, chunks, headers, outcome, reads):
    body = Body(chunks, headers)

    class Pool:
        def __init__(self, *_, **__):
            pass

        def urlopen(self, *_, **__):
            return body

        def close(self):
            pass

    monkeypatch.setattr(fetcher, "resolve", lambda *args: "1.1.1.1")
    monkeypatch.setattr(fetcher.urllib3, "HTTPConnectionPool", Pool)
    args = ("http://example.org/", 3, monotonic() + 2, Event())
    if outcome is None:
        assert fetcher.get_once(*args).body == b"abc"
    else:
        with pytest.raises(fetcher.FetchError) as caught:
            fetcher.get_once(*args)
        assert caught.value.outcome == outcome
    assert body.read_calls == reads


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
