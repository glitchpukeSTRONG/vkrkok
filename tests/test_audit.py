from threading import Event
from time import monotonic

import pytest
from openpyxl import load_workbook

from app.audit import Result, audit_batch, audit_one, inputs, read_input
from app.export import export, safe
from app.fetcher import Fetcher, FetchError, Reply, canonical, public_ip, resolve
from app.storage import History

PAGE = "https://example.org/a"


def fetch(responses):
    calls = []

    def transport(url, limit, deadline, stop):
        calls.append(url)
        if url.endswith("/robots.txt") and url not in responses:
            return Reply(url, 404, {}, b"")
        result = responses[url]
        if isinstance(result, Exception):
            raise result
        status, headers, body = result
        return Reply(url, status, headers, body)

    return Fetcher(transport), calls


@pytest.mark.parametrize(
    "value",
    [
        "ftp://host/",
        "https://x:8000",
        "http://u:p@x",
        "https://x\\q",
        "https://x y",
        "http://[::1",
        "http://x:0",
        "not-a-url",
    ],
)
def test_bad_input(value):
    with pytest.raises(FetchError):
        canonical(value)


@pytest.mark.parametrize(
    "ip",
    [
        "127.0.0.1",
        "192.168.10.1",
        "169.254.169.254",
        "100.64.0.1",
        "224.1.1.1",
        "::1",
        "fd00::1",
        "::ffff:127.0.0.1",
        "168.63.129.16",
    ],
)
def test_non_public(ip):
    assert not public_ip(ip)


def test_pinned_connection(monkeypatch):
    from app import fetcher

    calls = []
    resolved = []

    def resolver(*args, **kwargs):
        resolved.append(args[0])
        return [(2, 1, 6, "", ("93.184.216.34", 443))]

    class Stream(fetcher.httpcore.AsyncNetworkStream):
        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            calls.append(server_hostname)
            assert ssl_context.check_hostname
            return self

        async def write(self, buffer, timeout=None):
            calls.append(buffer)

        async def read(self, max_bytes, timeout=None):
            raise fetcher.httpcore.ReadTimeout()

        async def aclose(self):
            pass

    async def connect(self, host, port, **kwargs):
        calls.append((host, port))
        return Stream()

    monkeypatch.setattr(fetcher.socket, "getaddrinfo", resolver)
    monkeypatch.setattr(fetcher.httpcore.AnyIOBackend, "connect_tcp", connect)
    with pytest.raises(FetchError, match="время"):
        fetcher.get_once(PAGE, 100, monotonic() + 2, Event())
    assert resolved == ["example.org"]
    assert calls[:2] == [("93.184.216.34", 443), "example.org"]
    assert b"GET /a HTTP/1.1\r\nHost: example.org\r\n" in b"".join(calls[2:])


def test_private_redirect(monkeypatch):
    from app import fetcher

    calls = []

    def transport(url, limit, deadline, stop):
        calls.append(url)
        if url.startswith("https://example.org"):
            return (
                Reply(url, 404, {}, b"")
                if url.endswith("robots.txt")
                else Reply(url, 302, {"location": "http://127.0.0.1/hidden"}, b"")
            )
        return fetcher.get_once(url, limit, deadline, stop)

    monkeypatch.setattr(
        fetcher.socket,
        "getaddrinfo",
        lambda *a, **k: [(2, 1, 6, "", ("127.0.0.1", 80))],
    )
    res = audit_one(1, PAGE, Fetcher(transport), None, Event())
    assert res.outcome == "Адрес заблокирован" and res.http is None
    assert res.final == "http://127.0.0.1/hidden"
    assert res.final not in calls


def test_mixed_dns(monkeypatch):
    monkeypatch.setattr(
        "socket.getaddrinfo",
        lambda *a, **k: [
            (2, 1, 6, "", ("1.1.1.1", 443)),
            (2, 1, 6, "", ("10.0.0.1", 443)),
        ],
    )
    with pytest.raises(FetchError, match="непубличный"):
        resolve(PAGE, monotonic() + 1, Event())


@pytest.mark.parametrize(
    "response,outcome",
    [
        ((403, {}, b""), "Отказ в доступе"),
        ((404, {}, b""), "Ошибка HTTP"),
        ((200, {"content-type": "application/pdf"}, b"pdf"), "Неподдерживаемый формат"),
        (
            (200, {"content-type": "text/html"}, b"<script>load()</script>"),
            "Недостаточно текста",
        ),
        (
            (
                200,
                {"content-type": "text/html"},
                b"<main id=root></main><script src='/ui.js'></script>",
            ),
            "Возможна динамическая страница",
        ),
        (FetchError("Таймаут", "время", PAGE), "Таймаут"),
    ],
)
def test_technical(response, outcome):
    f, _ = fetch({PAGE: response})
    row = audit_one(2, PAGE, f, None, Event())
    assert row.outcome == outcome and row.probability is None


def test_robots():
    f, calls = fetch(
        {"https://example.org/robots.txt": (200, {}, b"User-agent: *\nDisallow: /a")}
    )
    res = audit_one(1, PAGE, f, None, Event())
    assert res.outcome == "Ограничение robots.txt" and PAGE not in calls


def test_redirect_page():
    text = (
        "Учебный пример объясняет понятие переменной и рассматривает способы решения задачи. "
        * 4
    )
    body = f"<html><title>Урок</title><article>{text}</article></html>".encode()
    target = "https://example.net/q"
    f, calls = fetch(
        {
            PAGE: (301, {"location": target}, b""),
            target: (200, {"content-type": "text/html; charset=utf-8"}, body),
        }
    )
    row = audit_one(2, PAGE, f, None, Event())
    assert row.title == "Урок" and row.fragment.startswith("Учебный пример")
    assert row.final == target and row.original == PAGE and row.http == 200
    assert row.outcome == "Текст извлечён"
    assert len([c for c in calls if c.endswith("/robots.txt")]) == 2


def test_batch_and_cancel():
    items = inputs(PAGE + "\nhttps://EXAMPLE.org:443/a#x\nwrong")
    assert items == [(1, PAGE), (3, "wrong")]
    f, _ = fetch({PAGE: (403, {}, b"")})
    assert {r.line for r in audit_batch(items, f, None, Event())} == {1, 3}
    event = Event()
    event.set()
    assert not list(audit_batch(items, f, None, event))


def test_csv_multiline_url_stays_one_invalid_record(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        'url,описание\n"https://example.org/a\nhttps://example.net",пример\n'
        '"https://example.org/b\n",пример\nhttps://example.org/valid,пример\n',
        encoding="utf-8",
    )
    invalid = "(перенос строки в поле URL)"
    assert inputs(read_input(source)) == [
        (1, invalid),
        (2, invalid),
        (3, "https://example.org/valid"),
    ]


def test_history_export_import(tmp_path):
    h = History(tmp_path / "test.sqlite")
    r = Result(
        2,
        PAGE,
        "2026-01-03T08:00:00+00:00",
        title=" =1+1",
        http=200,
        outcome="Оценено",
        probability=0.51,
        fragment="\t@formula",
    )
    run = h.begin(1, None)
    h.save(run, r)
    h.finish(run, "Завершена")
    assert History(h.path).runs()[0]["state"] == "Завершена"
    rows = h.search("example", "Оценено", run)
    assert rows[0]["line"] == 2 and not h.search("нет")
    for suffix in ["csv", "xlsx"]:
        path = tmp_path / f"result.{suffix}"
        export(path, rows)
        if suffix == "csv":
            assert read_input(path) == PAGE
        else:
            book = load_workbook(path)
            assert all(c.data_type != "f" for c in book.active[2])
            assert book.active["I2"].value == 0.51
            assert book.active["B2"].hyperlink.target == PAGE
    assert safe(" \t=1+2").startswith("'") and safe("\x01+1").startswith("'")
    assert safe("　＝1+1").startswith("'")
    assert safe(-0.2) == -0.2
