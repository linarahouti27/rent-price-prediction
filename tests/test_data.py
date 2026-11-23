import pandas as pd

from src.data.cleaning import apply_sanity_filter, extract_house_type
from src.data.splitting import hash_split


def test_extract_house_type_finds_villa():
    assert extract_house_type("https://site.ma/villa-a-louer-rabat") == "villa"


def test_extract_house_type_finds_studio():
    assert extract_house_type("https://site.ma/studio_meuble") == "studio"


def test_extract_house_type_defaults_to_appartement():
    assert extract_house_type("https://site.ma/bel-appart-agdal") == "appartement"


def test_hash_split_is_deterministic():
    # the same URL must always land in the same split
    url = "https://site.ma/annonce/123"
    assert hash_split(url) == hash_split(url)


def test_hash_split_is_roughly_80_20():
    splits = [hash_split(f"url-{i}") for i in range(10_000)]
    test_share = splits.count("test") / len(splits)
    assert 0.17 < test_share < 0.23


def test_sanity_filter_removes_outliers():
    df = pd.DataFrame(
        {
            "house_size": [80.0, 80.0, 5000.0],
            "price": [5000.0, 5000.0, 5000.0],
            "number_of_bedrooms": [2.0, 2.0, 2.0],
            "number_of_bathrooms": [1.0, 1.0, 1.0],
        }
    )
    bounds = {"size_low": 20, "size_high": 500, "price_low": 1000, "price_high": 50000}
    kept, removed = apply_sanity_filter(df, bounds)
    assert len(kept) == 2
    assert len(removed) == 1
