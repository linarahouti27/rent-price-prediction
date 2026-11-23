import pandas as pd
import pytest

from src.features.transformers import (
    DistrictMapper,
    KFoldTargetEncoder,
    RareDistrictBucketer,
    TextNormalizer,
)


def test_text_normalizer_lowercases_and_removes_accents():
    df = pd.DataFrame({"city": ["Fès"], "district": ["Hay Riad"]})
    out = TextNormalizer(columns=["city", "district"]).fit_transform(df)
    assert out.loc[0, "city"] == "fes"
    assert out.loc[0, "district"] == "hay riad"


def test_district_mapper_fills_missing_and_maps_names():
    df = pd.DataFrame({"city": ["rabat", "rabat"], "district": ["riyad", None]})
    mapping = {"rabat": {"riyad": "hay riad"}}
    out = DistrictMapper(city_mappings=mapping).fit_transform(df)
    assert list(out["district"]) == ["hay riad", "autre secteur"]


def test_rare_district_bucketer_groups_rare_districts():
    train = pd.DataFrame({"district": ["agdal"] * 5 + ["rare"]})
    bucketer = RareDistrictBucketer(min_count=5).fit(train)
    out = bucketer.transform(train)
    assert set(out["district"]) == {"agdal", "autre secteur"}


X = pd.DataFrame({"district": ["agdal"] * 3 + ["hassan"] * 3 + ["souissi"]})
y = pd.Series([10, 20, 30, 40, 50, 60, 70], dtype=float)


def test_known_district_gets_its_mean_price():
    encoder = KFoldTargetEncoder(col="district", smoothing=0).fit(X, y)
    result = encoder.transform(pd.DataFrame({"district": ["agdal"]}))
    assert result["district_target_enc"].iloc[0] == 20


def test_unknown_district_gets_global_mean():
    encoder = KFoldTargetEncoder(col="district", smoothing=0).fit(X, y)
    result = encoder.transform(pd.DataFrame({"district": ["autre secteur"]}))
    assert result["district_target_enc"].iloc[0] == 40


def test_smoothing_pulls_towards_global_avg():
    encoder = KFoldTargetEncoder(col="district", smoothing=10).fit(X, y)
    result = encoder.transform(pd.DataFrame({"district": ["agdal"]}))
    assert result["district_target_enc"].iloc[0] == pytest.approx(35.38, abs=0.01)


def test_no_leakage():
    encoder = KFoldTargetEncoder(col="district", smoothing=0)
    result = encoder.fit_transform(X, y)
    assert result["district_target_enc"].iloc[6] == 40
