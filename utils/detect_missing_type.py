# utils/detect_missing_type.py

import pandas as pd

def detect_missingness_type(df: pd.DataFrame) -> dict:
    """
    Basic rule-based detection of missing value types per column.
    Returns a dictionary like { column: 'MCAR' | 'MAR' | 'Complex' }
    """
    missing_types = {}

    for column in df.columns:
        if df[column].isnull().sum() == 0:
            continue  # No missing data

        # If missing appears random (low correlation)
        correlations = df.isnull().corr().get(column, pd.Series())
        if correlations.drop(index=column, errors='ignore').abs().max() < 0.1:
            missing_types[column] = "MCAR"
        elif correlations.drop(index=column, errors='ignore').abs().max() < 0.5:
            missing_types[column] = "MAR"
        else:
            missing_types[column] = "Complex"

    return missing_types
