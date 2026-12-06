import sqlite3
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


def test_context_import_preserves_rows_and_reuses_response(tmp_path):
    source = tmp_path / "references.csv"
    source.write_text(
        "ID;Дисциплина;Подпись из РПД;URL в РПД\n"
        "1;Математика;Сайт проекта;www.example.org\n"
        "2;Математика;Сайт проекта;www.example.org\n"
        "3;Статистика;Архивный банк данных проекта;https://www.example.org/\n",
        encoding="utf-8-sig",
    )
    url = "https://www.example.org/"
    body = "<title>Проект</title><p>Публичная главная страница проекта.</p>".encode()
    f, calls = fetch({url: (200, {"content-type": "text/html; charset=utf-8"}, body)})
    items = inputs(read_input(source, context=True), context=True)
    rows = list(audit_batch(items, f, None, Event()))
    assert len(rows) == 3 and calls.count(url) == 1
    assert rows[0].original == "www.example.org" and rows[0].discipline == "Математика"
    assert [r.review for r in rows] == ["Без отметки", "Без отметки", "Проверить назначение"]
    assert rows[2].purpose == "Недостаточно данных"


@pytest.mark.parametrize(
    "path,body,outcome",
    [
        ("/book", "<title>Captcha</title><p>Loading</p>", "Проверка браузера"),
        ("/page_error.asp", "<p>Ошибка в параметрах страницы. Уточните адрес.</p>", "Служебная страница"),
        ("/login", "<title>Вход в систему</title>", "Требуется вход"),
        ("/empty", "<title>Учебник по математике</title><script src='app.js'></script>", "Возможна динамическая страница"),
    ],
)
def test_successful_http_with_unavailable_content(path, body, outcome):
    url = "https://example.org" + path
    f, _ = fetch({url: (200, {"content-type": "text/html; charset=utf-8"}, body.encode())})
    row = audit_one(1, url, f, None, Event(), "Учебник по математике")
    assert row.http == 200 and row.outcome == outcome
    assert row.review == "Проверить доступ" and row.purpose == row.decision == "Недостаточно данных"
    assert row.probability is None


def test_context_redirect_and_language_are_independent():
    body = b"<title>Virtual machine utility</title><article>Download instructions for running a virtual machine on a personal computer are available under the downloads heading.</article>"
    public = "https://example.net/"
    f, _ = fetch({
        PAGE: (302, {"location": public}, b""),
        public: (200, {"content-type": "text/html"}, body),
    })
    moved = audit_one(1, PAGE, f, None, Event(), "Математический архив")
    assert moved.final == public and moved.purpose == "Вероятное несоответствие"
    row = audit_one(2, public, f, None, Event(), "Скачайте инструмент Virtual machine")
    assert row.access == "Доступен" and row.purpose == "Соответствует подписи"
    assert row.decision == "Недостаточно данных" and "кириллицы" in row.value_reason
    assert row.review == "Без отметки"


def test_opinion_about_education_does_not_change_purpose():
    text = "Архив геологических данных содержит каталог измерений и сведения о методике отбора проб. " * 3
    body = f"<title>Архив геологических данных</title><article>{text}</article>".encode()
    f, _ = fetch({PAGE: (200, {"content-type": "text/html; charset=utf-8"}, body)})

    class Model:
        name, version = "model2", "fixture"

        def predict(self, text):
            return 0.02, "Кандидат на пересмотр"

    row = audit_one(1, PAGE, f, Model(), Event(), "Архив геологических данных")
    assert row.review == "Без отметки" and row.purpose == "Соответствует подписи"
    assert row.probability == 0.02 and row.decision == "Ниже порога модели"


def test_invalid_redirect_reports_transition_and_stops():
    f, calls = fetch({PAGE: (302, {"location": "ftp://example.net/private"}, b"")})
    row = audit_one(1, PAGE, f, None, Event(), "Учебный ресурс")
    assert row.outcome == "Ошибка перехода" and row.http == 302 and row.final == PAGE
    assert row.review == "Проверить доступ" and not any("example.net" in url for url in calls)


def test_history_upgrade_keeps_old_rows_and_searches_new_context(tmp_path):
    path = tmp_path / "history.sqlite"
    db = sqlite3.connect(path)
    with db:
        db.executescript("""
            CREATE TABLE results (
                run_id INTEGER, line INTEGER NOT NULL, original TEXT, checked TEXT,
                final TEXT, http INTEGER, outcome TEXT, title TEXT, fragment TEXT,
                probability REAL, decision TEXT, model TEXT, error TEXT, seconds REAL,
                PRIMARY KEY (run_id,line));
            INSERT INTO results(run_id,line,original,title,decision) VALUES
                (1,1,'https://example.org/a','История','Кандидат на пересмотр');
            PRAGMA user_version=1;
        """)
    db.close()
    history = History(path)
    previous = history.search("история")[0]
    assert previous["decision"] == "Кандидат на пересмотр" and previous["purpose"] == ""
    run = history.begin(1, None)
    history.save(run, Result(2, PAGE, "2026-01-03T08:00:00+00:00", label="Учебник", discipline="Алгебра"))
    assert History(path).search("алгебра")[0]["label"] == "Учебник"
    with history.connection() as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 2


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
