"""Feature preprocessing for Phase 3 modeling.

``FeaturePreprocessor`` is kept in its own module so that saved pipelines
(joblib) reference ``src.preprocess.FeaturePreprocessor`` and reload correctly
in any context (running ``python -m src.modeling`` or importing the package).
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


class FeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Convert numeric feature table to float, median-impute, add missing flags,
    and standardize.

    Median values, the set of missing-indicator columns and the scaler are
    computed on the TRAINING data only and frozen for validation/test.
    """

    def __init__(self, missing_indicators: bool = True) -> None:
        self.missing_indicators = missing_indicators

    @staticmethod
    def _to_float(X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in X.columns:
            s = X[c]
            if pd.api.types.is_numeric_dtype(s):
                out[c] = s.astype("float64")
            else:
                raise TypeError(f"Feature column '{c}' is not numeric "
                                f"(dtype={s.dtype}); pipeline expects numeric features.")
        return out

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FeaturePreprocessor":
        Xf = self._to_float(X)
        self.medians_ = Xf.median()
        if self.missing_indicators:
            self.indicator_cols_ = [c for c in Xf.columns if Xf[c].isna().any()]
        else:
            self.indicator_cols_ = []
        self.feature_names_ = list(Xf.columns) + [
            f"{c}_is_missing" for c in self.indicator_cols_]
        self.scaler_ = StandardScaler()
        self.scaler_.fit(self._build_full(Xf))
        return self

    def _build_full(self, Xf: pd.DataFrame) -> pd.DataFrame:
        parts = [Xf.fillna(self.medians_).fillna(0.0)]
        if self.indicator_cols_:
            inds = pd.DataFrame(index=Xf.index)
            for c in self.indicator_cols_:
                inds[f"{c}_is_missing"] = Xf[c].isna().astype("float64")
            parts.append(inds)
        return pd.concat(parts, axis=1)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xf = self._to_float(X)
        full = self._build_full(Xf)
        arr = self.scaler_.transform(full)
        return pd.DataFrame(arr, index=Xf.index, columns=self.feature_names_)

    def get_feature_names_out(self, input_features: Any = None) -> list[str]:
        return list(self.feature_names_)
