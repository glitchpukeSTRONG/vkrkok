import csv
import io
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from bs4 import BeautifulSoup

from app.features import features, normalize, sufficient
from app.fetcher import FetchError, canonical
from app.models import LinearSVCAdapter
from app.purpose import INSUFFICIENT, MATCH, Evidence, assess_purpose, obstruction


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


URL_HEADERS = {"url", "адрес", "ссылка", "исходный url", "url в рпд"}
LABEL_HEADERS = {"подпись", "подпись из рпд", "label"}
DISCIPLINE_HEADERS = {"дисциплина", "discipline"}


def csv_rows(content):
    first_line = content.split("\n", 1)[0]
    for delimiter in (",", ";", "\t"):
        header = next(csv.reader([first_line], delimiter=delimiter), ())
        if any(cell.strip().casefold() in URL_HEADERS for cell in header):
            return csv.reader(io.StringIO(content), delimiter=delimiter, strict=True)
    try:
        dialect = csv.Sniffer().sniff(content[:4096], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    return csv.reader(io.StringIO(content), dialect, strict=True)


def request_url(value):
    return f"https://{value}" if value.casefold().startswith("www.") else value


def read_input(path, *, context=False):
    path = Path(path)
    if path.stat().st_size > 2_000_000:
        raise ValueError("Файл больше 2 МБ")
    content = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() != ".csv":
        return content
    rows = csv_rows(content)
    first = next(rows, [])
    names = [c.strip().lower() for c in first]
    col = next((i for i, c in enumerate(names) if c in URL_HEADERS), None)
    if col is None:
        col = 0
        records = [first] if first else []
        context_cols = ()
    else:
        records = []
        context_cols = ()
        if context:
            context_cols = tuple(
                next((i for i, name in enumerate(names) if name in keys), -1)
                for keys in (LABEL_HEADERS, DISCIPLINE_HEADERS)
            )
    records.extend(row for row in rows if row)
    result = []
    for row in records:
        value = row[col] if col < len(row) else "(пропущен URL)"
        if value != "".join(value.splitlines()):
            value = "(перенос строки в поле URL)"
        elif "\t" in value:
            value = "(табуляция в поле URL)"
        extra = [" ".join(row[i].split()) if 0 <= i < len(row) else "" for i in context_cols]
        result.append("\t".join([value, *extra]).rstrip("\t"))
    return "\n".join(result)


def inputs(content, *, context=False):
    result, seen = [], set()
    for line, value in enumerate(content.splitlines(), 1):
        context_fields = ()
        if context and "\t" in value:
            value, label, discipline = (value.split("\t", 2) + [""])[:3]
            context_fields = (label.strip(), discipline.strip())
        value = value.strip()
        if not value:
            if any(context_fields):
                result.append((line, "(пропущен URL)", *context_fields))
            continue
        if any(context_fields):
            result.append((line, value, *context_fields))
            continue
        try:
            key = canonical(request_url(value))
        except FetchError:
            result.append((line, value, *context_fields))
            continue
        if key not in seen:
            result.append((line, value, *context_fields))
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
    discipline: str = ""
    label: str = ""
    access: str = ""
    purpose: str = ""
    purpose_reason: str = ""
    value_reason: str = ""
    review: str = ""


EDUCATIONAL_LABELS = {
    "Кандидат на пересмотр": "Ниже порога модели",
    "Ручная проверка": "Пограничная оценка",
    "Повышенная образовательная ценность": "Выше порога модели",
}


def extract_evidence(reply):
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
            return Evidence("", normalize(reply.body.decode(charset or "utf-8", errors="replace")))
        except LookupError:
            return Evidence("", normalize(reply.body.decode("utf-8", errors="replace")))
    soup = BeautifulSoup(reply.body, "html.parser", from_encoding=charset)
    title = soup.title.get_text(" ", strip=True)[:300] if soup.title else ""
    meta = soup.select_one('meta[property="og:site_name"], meta[name="application-name"]')
    site_name = str(meta.get("content", ""))[:300] if meta else ""
    # Признак оболочки клиентского приложения, текст скрипта не выполняется.
    dynamic = bool(
        soup.select_one(
            "script[src], script[type=module], #__next, #__nuxt, #root, [ng-version]"
        )
    )
    headings = "\n".join(
        h.get_text(" ", strip=True)[:300] for h in soup.select("h1, h2", limit=24)
    )
    main_headings = "\n".join(h.get_text(" ", strip=True)[:300] for h in soup.select("h1", limit=4))
    links = normalize(" ".join(
        a.get_text(" ", strip=True)[:150] for a in soup.select("a[href]", limit=100)
    ))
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
    has_password = bool(article.select_one('input[type="password"]'))
    text = normalize(article.get_text(" ", strip=True))
    orphan_title = article.find("title")
    if orphan_title is not None and text == normalize(orphan_title.get_text(" ", strip=True)):
        text = ""
    return Evidence(title, text, dynamic, headings, links, has_password, site_name, main_headings)


def extract(reply):
    page = extract_evidence(reply)
    return page.title, page.text, page.dynamic


def assess_value(res, page, model, stop):
    res.access, res.outcome = "Доступен", "Текст извлечён"
    values = features(page.text)
    is_svc = isinstance(model, LinearSVCAdapter)
    if values[0] < 100 or values[1] < 15:
        res.value_reason = "В видимом тексте менее 100 символов или 15 слов."
    elif not is_svc and not sufficient(values):
        res.value_reason = "Доля кириллицы ниже 30% для выбранного режима."
    elif model is None:
        res.decision = "Модель не выбрана"
    elif stop.is_set():
        res.outcome = "Остановлено"
    elif is_svc:
        margin = model.page_margin(page)
        if margin is None:
            res.value_reason = "В тексте и заголовках нет признаков из словаря модели."
            return
        res.decision = ("Выше порога модели" if margin >= model.threshold else "Ниже порога модели")
        res.value_reason = f"Знаковая оценка LinearSVC {margin:.6f}. Порог {model.threshold:.6f}."
        res.outcome = "Оценено"
    else:
        res.probability, decision = model.predict(page.text)
        res.decision = EDUCATIONAL_LABELS.get(decision, decision)
        res.outcome = "Оценено"


def inspect_page(line, value, fetcher, model, stop):
    start = perf_counter()
    res = Result(
        line, value, now(), model=f"{model.name}/{model.version}" if model else ""
    )
    page = None
    res.access = INSUFFICIENT
    res.decision = INSUFFICIENT
    try:
        r = fetcher.fetch(request_url(value), stop)
        res.final, res.http = r.url, r.status
        if r.status in (401, 403, 407, 429):
            res.outcome, res.access = "Отказ в доступе", "Ограничен"
        elif not 200 <= r.status < 300:
            res.outcome, res.access = "Ошибка HTTP", "Ошибка HTTP"
        else:
            page = extract_evidence(r)
            res.title, res.fragment = page.title, page.text[:600]
            outcome, reason = obstruction(page, r.url)
            if outcome:
                res.outcome, res.error, res.access = outcome, reason, "Содержимое не получено"
            elif not page.text:
                res.outcome = (
                    "Возможна динамическая страница" if page.dynamic else "Недостаточно текста"
                )
                res.error = "В статическом ответе нет видимого текста ресурса."
            else:
                assess_value(res, page, model, stop)
    except FetchError as exc:
        res.outcome, res.error = exc.outcome, str(exc)
        res.final, res.http = exc.url or res.final, exc.status
        if exc.outcome == "Ограничение robots.txt":
            res.access = "Ограничен"
        elif exc.outcome == "Неподдерживаемый формат" and res.http is not None:
            res.access = "Получен ответ"
    except Exception as exc:
        # Изолируем сбой одной страницы, оставляем диагностику в карточке.
        res.outcome, res.error = "Ошибка обработки", str(exc)
    if res.decision == INSUFFICIENT and not res.value_reason:
        res.value_reason = res.error or res.outcome
    res.seconds = round(perf_counter() - start, 3)
    return res, page


def add_context(res, page, label, discipline):
    res.label, res.discipline = label, discipline
    if res.outcome in {"Остановлено", "Ошибка адреса"}:
        res.purpose, res.review = "Не проверено", "Не проверено"
    elif res.access != "Доступен":
        res.purpose, res.review = INSUFFICIENT, "Проверить доступ"
        res.purpose_reason = res.error or res.outcome
    elif label:
        res.purpose, res.purpose_reason = assess_purpose(
            label, request_url(res.original), res.final, page
        )
        res.review = "Без отметки" if res.purpose == MATCH else "Проверить назначение"
    else:
        res.purpose, res.review = "Подпись не задана", "—"
    return res


def audit_one(line, value, fetcher, model, stop, label="", discipline=""):
    res, page = inspect_page(line, value, fetcher, model, stop)
    return add_context(res, page, label, discipline)


def inspect_group(group, fetcher, model, stop):
    line, value, *_ = group[0]
    base, page = inspect_page(line, value, fetcher, model, stop)
    return [
        add_context(replace(base, line=line, original=value), page, *(context or ("", "")))
        for line, value, *context in group
    ]


def audit_batch(items, fetcher, model, stop: threading.Event):
    groups = {}
    for item in items:
        try:
            key = canonical(request_url(item[1]))
        except FetchError:
            key = item[0]
        groups.setdefault(key, []).append(item)
    queue = iter(groups.values())
    pending = set()
    with ThreadPoolExecutor(max_workers=4) as executor:
        while True:
            while len(pending) < 4 and not stop.is_set():
                item = next(queue, None)
                if item is None:
                    break
                pending.add(executor.submit(inspect_group, item, fetcher, model, stop))
            if not pending:
                break
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                yield from future.result()
