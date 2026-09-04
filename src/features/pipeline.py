import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer, StandardScaler

from src.features.transformers import (
    TextNormalizer,
    DistrictMapper,
    RareDistrictBucketer,
    KFoldTargetEncoder,
)

from src.features.constants import DISTRICT_MAP

def build_cleaning_pipeline():
	return Pipeline([
    ("text_clean", TextNormalizer(columns=["district", "city"])),
    ("district_map", DistrictMapper(city_mappings=DISTRICT_MAP)),
    ("rare_bucket", RareDistrictBucketer(min_count=5))
])

def build_preprocessor():
	return  ColumnTransformer([
    ("district_enc", Pipeline([
        ("encode", KFoldTargetEncoder(col="district", n_splits=5, smoothing=10)),
        ("scale", StandardScaler())
    ]), ["district"]),

    ("city_ohe", OneHotEncoder(handle_unknown="ignore", drop='first'), ["city"]),
    ("type_ohe", OneHotEncoder(handle_unknown="ignore", drop='first'), ["house_type"]),

    ("size_transform", Pipeline([
        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler())
    ]), ["house_size"]),

    ("num_scale", StandardScaler(), ["number_of_bedrooms", "number_of_bathrooms"]),
])