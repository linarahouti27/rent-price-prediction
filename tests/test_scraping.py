from src.scraping.avito import parse_price


def test_parse_price_removes_spaces_and_currency():
    assert parse_price("7 500 DH") == 7500


def test_parse_price_empty_string_returns_none():
    assert parse_price("") is None


def test_parse_price_text_without_digits_returns_none():
    assert parse_price("avito") is None

