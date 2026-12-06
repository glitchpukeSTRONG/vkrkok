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
DOMAIN = re.compile(r"\b(?:[a-z0-9-]+\.)+(?:ru|org|com|net|edu|gov|рф)\b", re.I)
QUOTED = re.compile(r'«([^»]+)»|“([^”]+)”|"([^"]+)"')
NUMBERED_NAME = re.compile(r"\b([A-ZА-ЯЁ]{2,10})[\s:–-]*([0-9]+(?:[.-][0-9]+)*)\b")
ORGANIZATION = re.compile(
    r"\b(?:(?-i:[A-ZА-ЯЁ][a-zа-яё-]+)\s+){0,4}"
    r"(?:университет\w*|институт\w*|академи\w*|university|institute|college|academy)"
    r"(?:\s+(?:имени|of|the|and|(?-i:[A-ZА-ЯЁ][a-zа-яё-]+))){0,4}\b",
    re.I,
)
GENERIC = {
    word[:5]
    for word in (
        "сайт портал ресурс страница база банк архив данные данных пособие учебник учебное "
        "издание официальный образовательный электронный цифровой научный основной "
        "справочный профильный гид новый профессиональная инструмент online материалы доступ раздел "
        "для and the for site page www ru org com electronic digital official web introduction"
    ).split()
}
ACRONYM_EXCLUSIONS = {"it", "ит", "ис", "по", "впо", "спо", "рпд", "api", "pdf", "www", "html"}
ORGANIZATION_TERMS = {"униве", "инсти", "акаде", "unive", "insti", "colle", "acade", "имени"}
KINDS = (
    (r"калькулятор", r"калькулятор|calculator"),
    (r"хостинг", r"repositor|git hosting|code review|репозитори"),
    (r"сайт сообщества", r"публикаци|стать[ия]|articles|community"),
    (r"справочная правовая", r"законодательств|законы|правовая система"),
    (r"новост\w*|\bnews\b", r"новост|news"),
    (r"библиотек\w*|library|libraries", r"библиотек|librar|архив публикаций"),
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
    site_name: str = ""
    main_headings: str = ""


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


def words(text):
    return WORD.findall(text.casefold().replace("ё", "е"))


def terms(text):
    return {word[:5] for word in words(text) if len(word) >= 3} - GENERIC


def host(url):
    return (urlsplit(url).hostname or "").removeprefix("www.")


def named_claims(label):
    domains = {match.group().casefold().removeprefix("www.") for match in DOMAIN.finditer(label)}
    text = DOMAIN.sub(" ", label)
    names = [next(group for group in match.groups() if group is not None) for match in QUOTED.finditer(text)]
    rest = QUOTED.sub(" ", text)
    for match in ORGANIZATION.finditer(rest):
        candidate = match.group()
        if terms(candidate) - ORGANIZATION_TERMS:
            names.append(candidate)
    covered = {word for name in names for word in words(name)}
    for match in WORD.finditer(rest):
        token = match.group()
        folded = token.casefold()
        acronym = token.isupper() and len(token) <= 10
        mixed_case = any(ch.isupper() for ch in token[1:]) and not token.isupper()
        proper = token[:1].isupper() and bool(rest[:match.start()].strip()) and bool(terms(token))
        prefix_name = (
            match.start() == 0 and token[:1].isupper() and bool(terms(token))
            and any(re.search(wanted, rest[match.end():], re.I) for wanted, _ in KINDS)
        )
        if folded not in covered | ACRONYM_EXCLUSIONS and (acronym or mixed_case or proper or prefix_name):
            names.append(token)
    if not names and not domains and not re.search(r"\b(?:по|о|для|about|for|on)\b", rest, re.I):
        _, remainder = type_evidence(rest, "")
        tokens = [word for word in words(remainder) if word[:5] in terms(remainder)]
        if len(tokens) == 1 and len(tokens[0]) <= 4 and len(tokens[0]) >= 3:
            names.append(tokens[0])
    return names, domains


def has_name(name, primary):
    expected = words(name)
    if not expected:
        return False
    if len(expected) == 1:
        return expected[0] in words(primary)
    # Составные имена сравниваются внутри одного заголовка или имени сайта.
    normalized = [word[:6] for word in expected]
    for line in primary.splitlines():
        actual = [word[:6] for word in words(line)]
        if any(actual[i:i + len(normalized)] == normalized for i in range(len(actual))):
            return True
    return False


def all_identifiers_found(identifiers, primary):
    return all(
        re.search(rf"(?<!\w){re.escape(prefix)}[\s:–-]*{re.escape(number)}(?![\w.-])", primary, re.I)
        for prefix, number in identifiers
    )


def type_evidence(label, visible):
    topic_label = label
    checks = []
    if REPOSITORY.search(label):
        checks.append(bool(REPOSITORY.search(visible)))
    for wanted, found in KINDS:
        if re.search(wanted, label, re.I):
            checks.append(bool(re.search(found, visible, re.I)))
            topic_label = re.sub(wanted, " ", topic_label, flags=re.I)
    return (all(checks) if checks else None), topic_label


def format_signal(name, value):
    if value is None:
        return f"{name} — не заявлено."
    status = "подтверждено" if value else "не подтверждено"
    return f"{name} — {status}."


def assess_purpose(label, original, final, evidence):
    identity_text = f"{evidence.title}\n{evidence.site_name}\n{evidence.main_headings}"
    content = f"{identity_text}\n{evidence.headings}\n{evidence.text}"
    names, domains = named_claims(label)
    identifiers = NUMBERED_NAME.findall(label)
    identifier_parts = {part for prefix, number in identifiers for part in (prefix, prefix + number)}
    final_host = host(final)
    identity = None
    if names or domains or identifiers:
        identity = all(has_name(name, identity_text) for name in names if name not in identifier_parts) and all(
            final_host == domain or final_host.endswith("." + domain) for domain in domains
        )
        identity = identity and all_identifiers_found(identifiers, identity_text)
    kind, theme_label = type_evidence(label, f"{content}\n{evidence.links}")
    topic = terms(DOMAIN.sub(" ", theme_label)) - ORGANIZATION_TERMS
    for name in names:
        topic -= terms(name)
    topic -= {"библи", "серви", "архив", "учебн", "систе", "загру", "скача"}
    topical = None
    if topic:
        required = (2 * len(topic) + 2) // 3
        topical = len(topic & terms(content)) >= required

    signals = (kind, identity, topical)
    reason = " ".join(format_signal(name, value) for name, value in zip(
        ("Тип ресурса", "Идентичность", "Тематика"), signals
    ))
    source, target = urlsplit(original), urlsplit(final)
    lost_path = (
        (source.path not in ("", "/") or source.query)
        and target.path in ("", "/")
        and not target.query
    )
    redirected = host(original) != final_host or lost_path
    if False not in signals and True in signals and (not redirected or identity is True):
        return MATCH, reason
    if redirected:
        return MISMATCH, f"После перехода изменился сайт или потерялся путь к разделу. {reason}"
    return INSUFFICIENT, reason
