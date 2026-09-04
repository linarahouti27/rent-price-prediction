import re
import unicodedata
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from src.features.constants import DISTRICT_MAP
from sklearn.model_selection import KFold, cross_val_score
from urllib.parse import unquote

#--- Step 1 : normalize city/district text ---
class TextNormalizer(BaseEstimator, TransformerMixin):
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        for col in self.columns:
            X[col] = X[col].apply(self._clean)
        return X

    def _clean(self, s):
        if pd.isna(s):
            return s  # leave NaN as-is, let DistrictMapper handle filling it later
        s = str(s).lower()
        return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("utf-8")

# --- Step 2: extract house_type from url when missing ---
class HouseTypeExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        mask = X["house_type"].isna()
        X.loc[mask, "house_type"] = X.loc[mask, "offer_url"].apply(self._extract)
        return X

    def _extract(self, url):
        # decode %C3%A9 etc and _ /- separators into spaces for clean word matching
        decoded = unquote(url).lower()
        decoded = re.sub(r'[_\-]', ' ', decoded)
        # priority order matters: villa/maison first, then studio, else appartement
        if re.search(r'\bvilla\b|\bmaison\b', decoded):
            return 'villa'
        elif re.search(r'\bstudio\b', decoded):
            return 'studio'
        else:
            return 'appartement'

# --- Step 3: fill missing district, apply per-city mapping ---
class DistrictMapper(BaseEstimator, TransformerMixin):
    def __init__(self, city_mappings: dict):
        self.city_mappings = city_mappings

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        X["district"] = X["district"].fillna("autre secteur")

        def map_row(row):
            mapping = self.city_mappings.get(row["city"], {})
            return mapping.get(row["district"], row["district"])

        X["district"] = X.apply(map_row, axis=1)
        return X

# --- Step 4: bucket rare districts (LEARNED — fit on train only!) ---
class RareDistrictBucketer(BaseEstimator, TransformerMixin):
    def __init__(self, min_count=10):
        self.min_count = min_count

    def fit(self, X, y=None):
        counts = X["district"].value_counts()
        self.valid_districts_ = set(counts[counts >= self.min_count].index)
        return self

    def transform(self, X):
        X = X.copy()
        X["district"] = X["district"].where(
            X["district"].isin(self.valid_districts_), "autre secteur"
        )
        return X

#--- Step 5 : K-fold Target Encoding ---
class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, col, n_splits=5, smoothing=10, random_state=42):
        self.col = col
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def _smoothed_means(self, X_col, y):
        df = pd.DataFrame({self.col: X_col, "target": y})
        agg = df.groupby(self.col)["target"].agg(["mean", "count"])
        smoothed = (agg["mean"] * agg["count"] + self.global_mean_ * self.smoothing) / \
                   (agg["count"] + self.smoothing)
        return smoothed

    def fit(self, X, y):
        # fits the FINAL map used later on test/inference data
        X_col = X[self.col] if isinstance(X, pd.DataFrame) else pd.Series(X.ravel())
        y = pd.Series(y).reset_index(drop=True)
        X_col = X_col.reset_index(drop=True)

        self.global_mean_ = y.mean()
        self.encoding_map_ = self._smoothed_means(X_col, y)
        return self
    
    def fit_transform(self, X, y=None):
        X_col = X[self.col] if isinstance(X, pd.DataFrame) else pd.Series(X.ravel())
        y = pd.Series(y).reset_index(drop=True)
        X_col = X_col.reset_index(drop=True)

        self.global_mean_ = float(y.mean())
        oof = pd.Series(index=X_col.index, dtype=float)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for train_idx, val_idx in kf.split(X_col):
            fold_means = self._smoothed_means(X_col.iloc[train_idx], y.iloc[train_idx])
            mapped = X_col.iloc[val_idx].map(fold_means).astype(float)   # <-- force float
            oof.iloc[val_idx] = mapped

        oof = oof.fillna(self.global_mean_).astype(float)

        self.encoding_map_ = self._smoothed_means(X_col, y)
        return oof.to_frame(name=f"{self.col}_target_enc")

    def transform(self, X):
        X_col = X[self.col] if isinstance(X, pd.DataFrame) else pd.Series(X.ravel())
        encoded = X_col.map(self.encoding_map_).fillna(self.global_mean_).astype(float)
        return encoded.to_frame(name=f"{self.col}_target_enc")

    def get_feature_names_out(self, input_features=None):
        return np.array([f"{self.col}_target_enc"])

