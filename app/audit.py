import csv
import io
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from bs4 import BeautifulSoup

from app.features import features, normalize, sufficient
from app.fetcher import FetchError, canonical


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_input(path):
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise ValueError("Файл больше 2 МБ")
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".csv":
        return content
    try:
        dialect = csv.Sniffer().sniff(content[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    rows = csv.reader(io.StringIO(content), dialect, strict=True)
    first = next(rows, [])
    names = [c.strip().lower() for c in first]
    col = next(
        (
            i
            for i, c in enumerate(names)
            if c in ("url", "адрес", "ссылка", "исходный url")
        ),
        None,
    )
    if col is None:
        col = 0
        result = first[:1]
    else:
        result = []
    result.extend(
        row[col] if col < len(row) else "(пропущен URL)" for row in rows if row
    )
    # Многострочное поле CSV остаётся одной ошибочной записью в редакторе URL.
    return "\n".join(
        value if value == "".join(value.splitlines()) else "(перенос строки в поле URL)"
        for value in result
    )


def inputs(content):
    result, seen = [], set()
    for line, value in enumerate(content.splitlines(), 1):
        value = value.strip()
        if not value:
            continue
        try:
            key = canonical(value)
        except FetchError:
            result.append((line, value))
            continue
        if key not in seen:
            result.append((line, value))
            seen.add(key)
    return result


@dataclass
class Result:
    line: int
    original: str
    checked: str
    final: str = ""
    http: int | None = None
    outcome: str = ""
    title: str = ""
    fragment: str = ""
    probability: float | None = None
    decision: str = ""
    model: str = ""
    error: str = ""
    seconds: float = 0


def extract(reply):
    mime = reply.headers.get("content-type", "").split(";")[0].strip().lower()
    if mime not in ("text/html", "application/xhtml+xml", "text/plain"):
        raise FetchError(
            "Неподдерживаемый формат", mime or "MIME не указан", reply.url, reply.status
        )
    charset = None
    for part in reply.headers.get("content-type", "").split(";")[1:]:
        key, _, val = part.strip().partition("=")
        if key.lower() == "charset":
            charset = val.strip("'\" ")
    if mime == "text/plain":
        try:
            return (
                "",
                normalize(reply.body.decode(charset or "utf-8", errors="replace")),
                False,
            )
        except LookupError:
            return "", normalize(reply.body.decode("utf-8", errors="replace")), False
    soup = BeautifulSoup(reply.body, "html.parser", from_encoding=charset)
    title = soup.title.get_text(" ", strip=True)[:300] if soup.title else ""
    # Признак оболочки клиентского приложения, текст скрипта не выполняется.
    dynamic = bool(
        soup.select_one(
            "script[src], script[type=module], #__next, #__nuxt, #root, [ng-version]"
        )
    )
    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "noscript",
            "template",
            "head",
        ]
    ):
        tag.decompose()
    article = soup.find("article") or soup.find("main") or soup.body or soup
    return title, normalize(article.get_text(" ", strip=True)), dynamic


def audit_one(line, value, fetcher, model, stop):
    start = perf_counter()
    res = Result(
        line, value, now(), model=f"{model.name}/{model.version}" if model else ""
    )
    try:
        r = fetcher.fetch(value, stop)
        res.final, res.http = r.url, r.status
        if r.status in (401, 403, 407, 429):
            res.outcome = "Отказ в доступе"
        elif not 200 <= r.status < 300:
            res.outcome = "Ошибка HTTP"
        else:
            res.title, text, dynamic = extract(r)
            res.fragment = text[:600]
            if not sufficient(features(text)):
                res.outcome = (
                    "Возможна динамическая страница"
                    if dynamic
                    else "Недостаточно текста"
                )
                res.decision = "Ручная проверка"
            elif model is None:
                res.outcome, res.decision = "Текст извлечён", "Модель не выбрана"
            elif stop.is_set():
                res.outcome = "Остановлено"
            else:
                res.probability, res.decision = model.predict(text)
                res.outcome = "Оценено"
    except FetchError as exc:
        res.outcome, res.error = exc.outcome, str(exc)
        res.final, res.http = exc.url or res.final, exc.status
    except Exception as exc:
        # Изолируем сбой одной страницы, оставляем диагностику в карточке.
        res.outcome, res.error = "Ошибка обработки", str(exc)
    res.seconds = round(perf_counter() - start, 3)
    return res


def audit_batch(items, fetcher, model, stop: threading.Event):
    queue = iter(items)
    pending = set()
    with ThreadPoolExecutor(max_workers=4) as executor:
        while True:
            while len(pending) < 4 and not stop.is_set():
                item = next(queue, None)
                if item is None:
                    break
                pending.add(executor.submit(audit_one, *item, fetcher, model, stop))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield future.result()
