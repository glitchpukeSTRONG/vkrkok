import pytest

from app.purpose import INSUFFICIENT, MATCH, MISMATCH, Evidence, assess_purpose


@pytest.mark.parametrize("label", ["Электронная библиотека МГУ", "Электронная библиотека мгу"])
def test_shared_resource_type_cannot_verify_affiliation(label):
    address = "https://stories.example/"
    page = Evidence("Библиотека детективов и фантастики", "Коллекция детективов и фантастики")
    status, reason = assess_purpose(label, address, address, page)
    assert status == INSUFFICIENT
    assert "Тип ресурса — подтверждено" in reason
    assert "не подтверждено" in reason


@pytest.mark.parametrize("label", ["Электронная библиотека МГУ", "Электронная библиотека мгу"])
def test_acronym_in_an_article_or_longer_name_is_not_identity(label):
    address = "https://stories.example/"
    page = Evidence("Электронная библиотека МГУП", "Подборка включает издания МГУ.", headings="Газета МГУ")
    status, reason = assess_purpose(label, address, address, page)
    assert status == INSUFFICIENT and "Идентичность — не подтверждено" in reason


def test_claimed_organization_from_page_identity_and_type():
    address = "https://library.example/"
    page = Evidence("Каталог библиотеки", "Книги и статьи", site_name="Библиотека Университета Севера")
    status, reason = assess_purpose("Библиотека Университета Севера", address, address, page)
    assert status == MATCH and "Идентичность — подтверждено" in reason


def test_identity_match_does_not_replace_topic_evidence():
    address = "https://source.example/"
    page = Evidence("Каталог библиотеки МГУ", "В каталоге описаны живопись и скульптура")
    status, reason = assess_purpose("Библиотека МГУ по геологии", address, address, page)
    assert status == INSUFFICIENT
    assert "Идентичность — подтверждено" in reason and "Тематика — не подтверждено" in reason


def test_identity_and_topic_do_not_replace_resource_type():
    address = "https://source.example/"
    page = Evidence("Семинары НГУ", "Геология. Анонсы лекций и семинаров.")
    status, reason = assess_purpose("Библиотека НГУ по геологии", address, address, page)
    assert status == INSUFFICIENT
    assert "Тип ресурса — не подтверждено" in reason and "Тематика — подтверждено" in reason


def test_generic_type_cannot_confirm_cross_host_redirect():
    page = Evidence("Library of detective books", "Mystery books.")
    status, _ = assess_purpose("Digital library", "https://source.example/", "https://other.example/", page)
    assert status == MISMATCH


def test_name_at_start_of_an_english_label_requires_primary_evidence():
    address = "https://stories.example/"
    page = Evidence("Detective library", "This page mentions Northbridge in an article.")
    status, reason = assess_purpose("Northbridge Library", address, address, page)
    assert status == INSUFFICIENT and "Идентичность — не подтверждено" in reason


def test_document_number_must_match_in_primary_evidence():
    address = "https://standards.example/"
    page = Evidence("ISO 9001 — Quality management systems", "The bibliography also lists ISO 9002.")
    good, _ = assess_purpose("ISO 9001", address, address, page)
    bad, reason = assess_purpose("ISO 9002", address, address, page)
    assert good == MATCH
    assert bad == INSUFFICIENT and "Идентичность — не подтверждено" in reason


def test_english_name_type_and_topic_are_evaluated_independently():
    address = "https://catalog.example/"
    page = Evidence("Northbridge University Library", "Open reading list for geology and earth sciences.")
    status, reason = assess_purpose("Library of Northbridge University for geology", address, address, page)
    assert status == MATCH
    for dimension in ("Тип ресурса", "Идентичность", "Тематика"):
        assert f"{dimension} — подтверждено" in reason
