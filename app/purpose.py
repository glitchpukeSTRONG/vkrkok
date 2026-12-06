"""Сопоставление подписи ссылки с видимым содержимым страницы."""

import re
from dataclasses import dataclass
from urllib.parse import urlsplit


INSUFFICIENT = "Недостаточно данных"
MATCH = "Соответствует подписи"
MISMATCH = "Вероятное несоответствие"

REPOSITORY = re.compile(
    r"\b(?:баз\w*|банк\w*|архив\w*)\s+(?:\w+\s+){0,2}данн\w*\b"
    r"|\bdata\s+(?:bank|archive|repository)\b",
    re.I,
)
WORD = re.compile(r"[a-zа-яё][a-zа-яё0-9]+|\d+[a-zа-яё][a-zа-яё0-9]*", re.I)
GENERIC = {
    word[:5]
    for word in (
        "сайт портал ресурс страница база банк архив данные данных пособие учебник учебное "
        "издание официальный образовательный online материалы доступ раздел для and the "
        "site page www ru org com"
    ).split()
}
KINDS = (
    (r"калькулятор", r"калькулятор|calculator"),
    (r"хостинг", r"repositor|git hosting|code review|репозитори"),
    (r"сайт сообщества", r"публикаци|стать[ия]|articles|community"),
    (r"справочная правовая", r"законодательств|законы|правовая система"),
    (r"новост", r"новост|news"),
    (r"библиотек", r"библиотек|library|архив публикаций"),
    (r"баз\w* ресурсов", r"информационная система|тематическ\w* подборк"),
    (r"скачайте|загрузите", r"скачать|загрузить|downloads?"),
)


@dataclass(frozen=True)
class Evidence:
    title: str
    text: str
    dynamic: bool = False
    headings: str = ""
    links: str = ""
    has_password: bool = False


def obstruction(evidence, final):
    """Диагностировать HTML-заглушки по основным признакам страницы."""
    main = f"{evidence.title}\n{evidence.headings}".casefold()
    body = evidence.text[:500].casefold()
    path = urlsplit(final).path.casefold()
    if re.search(
        r"(?m)^\s*(?:captcha\b|проверка браузера\b|just a moment\b|verify you are human\b)",
        main,
    ):
        return "Проверка браузера", "Сервер вернул проверочную страницу вместо ресурса."
    if re.search(r"(?:^|/)(?:page[_-])?error(?:[./_-]|$)", path) and re.search(
        r"ошибк|недостаточно прав|error|not found", main + "\n" + body
    ):
        return "Служебная страница", "Конечный адрес и видимый текст указывают на страницу ошибки."
    if len(evidence.text) < 500 and re.match(
        r"(?:ошибка в параметрах страницы|доступ запрещ[её]н|access denied|page not found)\b", body
    ):
        return "Служебная страница", "Вместо ресурса показано сообщение об ошибке доступа."
    if re.match(
        r"^\s*(?:404(?:\s|$)|403(?:\s|$)|страница не найдена|page not found|access denied)",
        evidence.title.casefold(),
    ):
        return "Служебная страница", "Заголовок ответа сообщает об ошибке доступа или отсутствующей странице."
    login_path = re.search(r"(?:^|/)(?:login|signin|sign-in|authenticate)(?:[./_-]|$)", path)
    login_title = re.search(r"(?m)^\s*(?:вход\b|авторизация\b|sign in\b|log in\b)", main)
    if (login_path or (evidence.has_password and login_title)) and re.search(
        r"вход|авторизаци|sign in|log in|password|пароль", main + "\n" + body
    ):
        return "Требуется вход", "Конечная страница предлагает войти в систему."
    return "", ""


def terms(text):
    tokens = WORD.findall(text.casefold().replace("ё", "е"))
    return {word[:5] for word in tokens if len(word) >= 3} - GENERIC


def host(url):
    return (urlsplit(url).hostname or "").removeprefix("www.")


def assess_purpose(label, original, final, evidence):
    primary = f"{evidence.title}\n{evidence.headings}"
    visible = f"{primary}\n{evidence.links}\n{evidence.text}"
    expected = terms(label)
    primary_hits = expected & terms(primary)
    all_hits = expected & terms(visible)
    domain_terms = terms(host(final).rsplit(".", 1)[0].replace("-", " "))
    identity = bool(domain_terms & terms(primary))
    moved = host(original) != host(final)

    if REPOSITORY.search(label) and not REPOSITORY.search(visible):
        return INSUFFICIENT, (
            "В открывшейся странице отсутствуют видимые признаки указанной базы или архива. "
            "Проверьте прямой адрес раздела."
        )

    source, target = urlsplit(original), urlsplit(final)
    lost_path = (
        (source.path not in ("", "/") or source.query)
        and target.path in ("", "/")
        and not target.query
    )
    if (moved or lost_path) and (len(primary_hits) < 2 or 3 * len(primary_hits) < 2 * len(expected)):
        return MISMATCH, (
            "После перехода изменился сайт или потерялся адрес раздела. "
            "Подпись в открывшемся содержимом не подтверждена."
        )

    if primary_hits and len(all_hits) >= min(2, len(expected)):
        return MATCH, "Название или заголовок и видимое содержимое подтверждают формулировку подписи."
    if source.path in ("", "/") and not source.query and any(
        re.search(wanted, label, re.I) and re.search(found, visible, re.I) for wanted, found in KINDS
    ):
        return MATCH, "Видимые элементы страницы подтверждают заявленный тип ресурса."
    if identity and len(all_hits) >= 2:
        return MATCH, "Заголовок подтверждает сайт, а видимый текст содержит признаки заявленной темы."
    return INSUFFICIENT, "По заголовку и видимому тексту назначение ссылки подтвердить не удалось."
