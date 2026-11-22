import re
from urllib.parse import unquote

import numpy as np
import pandas as pd


def drop_missing_rows(df):
    """Drop rows missing required numeric fields."""
    return df.dropna(
        subset=["price", "house_size", "number_of_bedrooms", "number_of_bathrooms"]
    )


def extract_house_type(url):
    """Extract house_type from URL"""
    # decode %C3%A9 etc and _ /- separators into spaces for clean word matching
    decoded = unquote(url).lower()
    decoded = re.sub(r"[_\-]", " ", decoded)

    # priority order matters: villa/maison first, then studio, else appartement
    if re.search(r"\bvilla\b|\bmaison\b", decoded):
        return "villa"
    elif re.search(r"\bstudio\b", decoded):
        return "studio"
    else:
        return "appartement"


def coerce_dtypes(df):
    """Force expected dtypes, drop rows where coercion introduced NaNs."""
    numeric_cols = ["price", "house_size", "number_of_bedrooms", "number_of_bathrooms"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    object_cols = ["district", "city", "house_type", "url"]
    for col in object_cols:
        df[col] = df[col].astype("object")

    return df.dropna(subset=numeric_cols)


def fit_sanity_bounds(df):
    """Compute bounds from TRAINING data only."""
    return {
        "size_low": np.percentile(df["house_size"], 1.2),
        "size_high": np.percentile(df["house_size"], 99.2),
        "price_low": np.percentile(df["price"], 10),
        "price_high": np.percentile(df["price"], 98),
    }


def apply_sanity_filter(df, bounds):
    """Apply pre-computed bounds to any set (train or test)."""
    mask = (
        df["house_size"].between(bounds["size_low"], bounds["size_high"])
        & df["price"].between(bounds["price_low"], bounds["price_high"])
        & df["number_of_bedrooms"].between(0, 10)
        & df["number_of_bathrooms"].between(0, 6)
        & (df["house_size"] / (df["number_of_bedrooms"] + 1)).between(10, 300)
    )
    return df[mask], df[~mask]
