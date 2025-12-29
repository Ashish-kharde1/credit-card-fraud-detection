"""Utility functions for fitting, saving, and loading categorical encoders.

This module creates simple, production-safe label encoders that:
- Preserve the exact category ordering from training (sorted for determinism).
- Add a dedicated unknown token so inference can gracefully handle unseen categories.
- Expose single-value transforms for easy use in request/row-level prediction.
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, Iterable, List

import pandas as pd

UNKNOWN_TOKEN = "__UNKNOWN__"


class SafeLabelEncoder:
    """Minimal label encoder that tolerates unseen categories at inference."""

    def __init__(self, classes: Iterable[str], unknown_token: str = UNKNOWN_TOKEN) -> None:
        unique = pd.Series(list(classes)).dropna().unique().tolist()
        unique = sorted(unique)
        if unknown_token not in unique:
            unique.append(unknown_token)
        self.unknown_token = unknown_token
        self.classes_: List[str] = unique
        self.class_to_index = {val: idx for idx, val in enumerate(self.classes_)}
        self.unknown_index = self.class_to_index[self.unknown_token]

    @classmethod
    def fit(cls, values: Iterable[str], unknown_token: str = UNKNOWN_TOKEN) -> "SafeLabelEncoder":
        return cls(values, unknown_token)

    def transform(self, values: Iterable[str]) -> List[int]:
        return [self.class_to_index.get(val, self.unknown_index) for val in values]

    def transform_one(self, value: str) -> int:
        return self.class_to_index.get(value, self.unknown_index)

    def choices(self, include_unknown: bool = False) -> List[str]:
        if include_unknown:
            return list(self.classes_)
        return [c for c in self.classes_ if c != self.unknown_token]


def fit_encoders(df: pd.DataFrame, cat_cols: List[str], unknown_token: str = UNKNOWN_TOKEN) -> Dict[str, SafeLabelEncoder]:
    encoders: Dict[str, SafeLabelEncoder] = {}
    for col in cat_cols:
        encoders[col] = SafeLabelEncoder.fit(df[col].astype(str), unknown_token=unknown_token)
    return encoders


def save_encoders(encoders: Dict[str, SafeLabelEncoder], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(encoders, f)


def load_encoders(path: str) -> Dict[str, SafeLabelEncoder]:
    with open(path, "rb") as f:
        return pickle.load(f)
