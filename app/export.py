import csv
import os
import re
import tempfile
import unicodedata
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from app.audit import request_url
from app.fetcher import FetchError, canonical

HEADERS = {
    "line": "Строка",
    "original": "Исходный URL",
    "final": "Конечный URL",
    "checked": "Время UTC",
    "http": "HTTP",
    "outcome": "Статус",
    "title": "Заголовок",
    "fragment": "Фрагмент",
    "probability": "Оценка модели P(класс 1)",
    "decision": "Образовательная ценность",
    "model": "Модель и версия",
    "error": "Ошибка",
    "seconds": "Время, с",
    "discipline": "Дисциплина",
    "label": "Подпись из РПД",
    "access": "Доступ к содержимому",
    "purpose": "Соответствие назначению",
    "purpose_reason": "Основание оценки назначения",
    "value_reason": "Основание образовательной оценки",
    "review": "Очередь проверки ссылки",
}


def safe(value):
    if not isinstance(value, str):
        return value
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]", "", value)
    prefix = unicodedata.normalize("NFKC", clean).lstrip(" \t\r\n\ufeff")[:1]
    if clean.startswith(("\t", "\r", "\n")) or prefix in (
        "=",
        "+",
        "-",
        "@",
    ):
        return "'" + clean
    return clean


def export(path, rows):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        values = ([safe(row.get(k)) for k in HEADERS] for row in rows)
        if path.suffix.lower() == ".xlsx":
            book = Workbook(write_only=True)
            sheet = book.create_sheet("Аудит")
            sheet.append(list(HEADERS.values()))
            for row in values:
                # Ссылки хранятся как отношения XLSX без формул.
                for i in (1, 2):
                    try:
                        target = canonical(request_url(row[i] or ""))
                    except FetchError:
                        continue
                    if row[4] is None:  # Пропустить адреса без ответа страницы.
                        continue
                    cell = WriteOnlyCell(sheet, value=row[i])
                    cell.hyperlink = target
                    cell.style = "Hyperlink"
                    row[i] = cell
                sheet.append(row)
            book.save(temp)
        elif path.suffix.lower() == ".csv":
            with temp.open("w", encoding="utf-8-sig", newline="") as out:
                writer = csv.writer(out, delimiter=";")
                writer.writerow(HEADERS.values())
                writer.writerows(values)
        else:
            raise ValueError("Выберите формат CSV или XLSX")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
