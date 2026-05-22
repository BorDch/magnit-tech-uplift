from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from .config import ID_COL, TARGET_COL, TREATMENT_COL


EXCLUDE_COLUMNS = {ID_COL, TARGET_COL, TREATMENT_COL}


def _looks_like_money_or_count(col: str) -> bool:
    """Heuristic for columns where log1p copy can be useful."""
    name = col.lower()
    patterns = [
        "rto", "spend", "sum", "amount", "revenue",
        "atv", "mtv", "cnt", "count", "num", "n_",
        "sku", "trn", "transaction", "purchase", "check",
    ]
    return any(p in name for p in patterns)


@dataclass
class FeatureBuilder:
    """Train/test-safe feature preparation.

    The class stores the exact feature list learned on train
    and then applies the same transformations to validation/test.
    """

    raw_feature_columns: list[str] = field(default_factory=list)
    categorical_columns: list[str] = field(default_factory=list)
    numeric_columns: list[str] = field(default_factory=list)
    missing_flag_columns: list[str] = field(default_factory=list)
    log_columns: list[str] = field(default_factory=list)
    final_columns: list[str] = field(default_factory=list)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.raw_feature_columns = [
            c for c in df.columns
            if c not in EXCLUDE_COLUMNS
        ]

        self.categorical_columns = []
        self.numeric_columns = []

        for col in self.raw_feature_columns:
            if col == "communication_type":
                self.categorical_columns.append(col)
                continue

            dtype = df[col].dtype
            if (
                pd.api.types.is_object_dtype(dtype)
                or pd.api.types.is_categorical_dtype(dtype)
                or pd.api.types.is_bool_dtype(dtype)
            ):
                self.categorical_columns.append(col)
            else:
                self.numeric_columns.append(col)

        self.missing_flag_columns = [
            col for col in self.raw_feature_columns
            if df[col].isna().any()
        ]

        self.log_columns = []
        for col in self.numeric_columns:
            if not _looks_like_money_or_count(col):
                continue

            values = pd.to_numeric(df[col], errors="coerce")
            if values.notna().sum() == 0:
                continue

            # log1p is safe only for non-negative columns.
            if values.min(skipna=True) >= 0:
                self.log_columns.append(col)

        final_columns = []
        final_columns.extend(self.raw_feature_columns)
        final_columns.extend([f"{c}__isna" for c in self.missing_flag_columns])
        final_columns.extend([f"{c}__log1p" for c in self.log_columns])

        self.final_columns = final_columns
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.raw_feature_columns:
            raise RuntimeError("FeatureBuilder is not fitted")

        data = {}

        for col in self.raw_feature_columns:
            if col in df.columns:
                data[col] = df[col].copy()
            else:
                data[col] = pd.Series(np.nan, index=df.index)

        out = pd.DataFrame(data, index=df.index)

        for col in self.categorical_columns:
            out[col] = out[col].astype("object")
            out[col] = out[col].where(out[col].notna(), "__MISSING__").astype(str)

        for col in self.numeric_columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
            out[col] = out[col].replace([np.inf, -np.inf], np.nan)

        extra = {}

        for col in self.missing_flag_columns:
            extra[f"{col}__isna"] = out[col].isna().astype("int8")

        for col in self.log_columns:
            values = pd.to_numeric(out[col], errors="coerce")
            values = values.clip(lower=0)
            extra[f"{col}__log1p"] = np.log1p(values)

        if extra:
            out = pd.concat([out, pd.DataFrame(extra, index=df.index)], axis=1)

        # Ensure the exact same order and no accidental extra columns.
        out = out.reindex(columns=self.final_columns)

        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def get_cat_features(self, X: pd.DataFrame) -> list[int]:
        """Return CatBoost categorical feature indices."""
        return [
            X.columns.get_loc(col)
            for col in self.categorical_columns
            if col in X.columns
        ]
