"""
Utility functions for type-aware cleaning and numeric detection.
"""
from typing import Iterable

import numpy as np
import pandas as pd

# Tokens that should be treated as missing / invalid entries
KNOWN_ERROR_TOKENS: set[str] = {
    "error",
    "unknown",
    "n/a",
    "na",
    "null",
    "",
    "-",
}


def _normalize_token(value: object) -> str:
    """Normalize a value to a lowercase string for comparison."""
    if value is None:
        return ""
    return str(value).strip().lower()


def clean_special_tokens(series: pd.Series) -> pd.Series:
    """
    Replace known error/placeholder tokens with NaN.

    This does NOT attempt to convert to numeric; it only standardizes obvious
    error markers so that downstream numeric conversion can work more reliably.
    """
    return series.apply(
        lambda v: np.nan if _normalize_token(v) in KNOWN_ERROR_TOKENS else v
    )


def is_mostly_numeric(series: pd.Series, threshold: float = 0.7) -> bool:
    """
    Heuristic to determine if a series should be treated as numeric.

    - Cleans known error tokens to NaN.
    - Attempts to convert non-null values to float.
    - If at least `threshold` fraction of non-null values are convertible,
      we treat the series as numeric-like.
    """
    if series.empty:
        return False

    cleaned = clean_special_tokens(series)
    non_null = cleaned.dropna()
    if non_null.empty:
        return False

    # Sample up to 500 values for efficiency
    sample = non_null.sample(
        n=min(500, len(non_null)),
        random_state=42,
    ).astype(str)

    convertible = 0
    for v in sample:
        try:
            float(v)
            convertible += 1
        except (TypeError, ValueError):
            continue

    frac = convertible / len(sample)
    return frac >= threshold


def coerce_numeric_series(series: pd.Series) -> pd.Series:
    """
    Clean known error tokens and convert to float, returning a numeric series.

    Non-convertible values become NaN.
    """
    cleaned = clean_special_tokens(series)
    return pd.to_numeric(cleaned, errors="coerce")


