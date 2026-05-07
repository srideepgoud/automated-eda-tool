"""
Lean profiling module for lightweight dataset analysis.
"""
from pathlib import Path
from typing import Dict, Any

import pandas as pd
import json

from file_utils import safe_read_csv
from logger_config import logger
from error_handler import handle_errors
from data_utils import KNOWN_ERROR_TOKENS, _normalize_token, is_mostly_numeric


@handle_errors(log_error=True, reraise=True)
def generate_lean_profile(
    input_csv: str | Path,
    profile_json: str | Path = "output/lean_profile.json",
    sample_json: str | Path = "output/sample_rows.json",
    sample_size: int = 50,
) -> None:
    """
    Generate a compact dataset profile and a small sample of rows
    for LLM-driven EDA, imputation, and visualization.
    
    Args:
        input_csv: Path to input CSV file
        profile_json: Path to save lean profile JSON
        sample_json: Path to save sample rows JSON
        sample_size: Number of rows to sample
    """
    input_path = Path(input_csv)
    profile_path = Path(profile_json)
    sample_path = Path(sample_json)
    
    logger.info(f"Generating lean profile for {input_path}")
    
    # Use safe_read_csv for encoding handling
    df = safe_read_csv(input_path)

    n_rows = len(df)

    # --- Basic shape ---
    shape = {"rows": df.shape[0], "columns": df.shape[1]}

    # --- Missing values (top 10 by count) ---
    missing_counts = df.isnull().sum()
    missing_top = missing_counts.sort_values(ascending=False).head(10).to_dict()

    # --- Unique counts (top 10 by uniqueness) ---
    unique_counts = df.nunique()
    unique_top = unique_counts.sort_values(ascending=False).head(10).to_dict()

    # --- Numeric stats (mean, std, min, max) ---
    numeric_stats: Dict[str, Dict[str, float]] = {}
    for col in df.select_dtypes(include="number").columns:
        desc = df[col].describe()
        numeric_stats[col] = {
            "mean": float(desc["mean"]),
            "std": float(desc["std"]),
            "min": float(desc["min"]),
            "max": float(desc["max"]),
        }

    # --- Top categories (categorical variables, top 5 values) ---
    top_cats: Dict[str, Dict[str, int]] = {}
    for col in df.select_dtypes(exclude="number").columns:
        vc = df[col].value_counts(dropna=True).head(5).to_dict()
        # Convert numpy.int64 to int
        top_cats[col] = {str(k): int(v) for k, v in vc.items()}

    # --- Column-level data quality metrics ---
    column_quality: Dict[str, Dict[str, float]] = {}
    for col in df.columns:
        series = df[col]
        missing = int(missing_counts.get(col, 0))
        missing_pct = float(missing) / n_rows * 100 if n_rows else 0.0

        # Count error-like tokens (only on non-null values)
        error_mask = series.dropna().apply(
            lambda v: _normalize_token(v) in KNOWN_ERROR_TOKENS
        )
        error_count = int(error_mask.sum())
        error_pct = float(error_count) / n_rows * 100 if n_rows else 0.0

        # Simple quality score (0–100)
        score = 100.0
        score -= min(50.0, missing_pct)          # missing can hurt up to 50 points
        score -= min(30.0, error_pct)            # error tokens can hurt up to 30 points
        score = max(0.0, min(100.0, score))

        column_quality[col] = {
            "missing_pct": round(missing_pct, 2),
            "error_pct": round(error_pct, 2),
            "quality_score": round(score, 1),
        }

    # --- Numeric correlations (top pairs) ---
    correlations_top = []
    numeric_df = df.select_dtypes(include="number")
    if numeric_df.shape[1] >= 2:
        corr_matrix = numeric_df.corr(numeric_only=True)
        pairs: list[tuple[str, str, float]] = []
        cols = list(corr_matrix.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                c = corr_matrix.iloc[i, j]
                if pd.notna(c):
                    pairs.append((cols[i], cols[j], float(c)))

        # Sort by absolute correlation descending and keep top 10
        pairs.sort(key=lambda x: abs(x[2]), reverse=True)
        for col_a, col_b, c in pairs[:10]:
            correlations_top.append(
                {"col_a": col_a, "col_b": col_b, "corr": round(c, 4)}
            )

    # --- Time / date-like columns overview ---
    time_columns: Dict[str, Dict[str, Any]] = {}
    for col in df.columns:
        series = df[col]
        # Try to infer datetime; if most non-null values can be parsed, treat as time-like
        try:
            parsed = pd.to_datetime(series, errors="coerce", infer_datetime_format=True)
        except Exception:
            continue

        non_null = parsed.dropna()
        if non_null.empty:
            continue

        frac_parsed = len(non_null) / len(series)
        if frac_parsed < 0.6:
            continue

        time_columns[col] = {
            "min": non_null.min().isoformat(),
            "max": non_null.max().isoformat(),
            "n_unique_dates": int(non_null.dt.date.nunique()),
        }

    # --- Final lean profile dict ---
    profile = {
        "shape": shape,
        "missing_top": missing_top,
        "unique_top": unique_top,
        "numeric_stats": numeric_stats,
        "top_cats": top_cats,
        "column_quality": column_quality,
        "correlations_top": correlations_top,
        "time_columns": time_columns,
    }

    # --- Save lean profile ---
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    with open(profile_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, ensure_ascii=False)

    # --- Row sampling ---
    sampled = df.sample(n=min(sample_size, len(df)), random_state=42)
    sample_rows = sampled.to_dict(orient="records")

    sample_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sample_path, "w", encoding="utf-8") as f:
        json.dump({"sample_rows": sample_rows}, f, indent=2, ensure_ascii=False)

    logger.info(f"Lean profile saved to {profile_path}")
    logger.info(f"Sample rows saved to {sample_path}")
