"""
Imputation module with improved error handling and type safety.
"""
from pathlib import Path
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
import json

from settings import settings
from logger_config import logger
from error_handler import handle_errors, ImputationError
from file_utils import safe_read_csv
from data_utils import is_mostly_numeric, coerce_numeric_series


@handle_errors(log_error=True, reraise=True)
def apply_imputation(
    input_csv: Path | str,
    plan: Dict[str, Dict[str, Any]],
    output_csv: Path | str,
    summary_json: Path | str
) -> None:
    """
    Apply imputation strategies to a dataset.
    
    Args:
        input_csv: Path to input CSV file
        plan: Imputation plan dictionary with structure:
            {
                "column_name": {
                    "chosen_method": str,
                    "reason": str,
                    "llm_suggestions": Dict[str, Any]
                }
            }
        output_csv: Path to save imputed dataset
        summary_json: Path to save imputation summary
        
    Raises:
        FileNotFoundError: If input file doesn't exist
        ImputationError: If imputation fails
    """
    input_path = Path(input_csv)
    output_path = Path(output_csv)
    summary_path = Path(summary_json)
    
    logger.info(f"Starting imputation for {input_path}")
    
    # Load data with proper encoding
    df = safe_read_csv(input_path)
    summary: Dict[str, Dict[str, Any]] = {}
    
    # Track statistics
    total_columns = len(plan)
    processed = 0
    successful = 0
    failed = 0
    
    for column, details in plan.items():
        processed += 1
        method = details.get("chosen_method", None)
        reason = details.get("reason", "")
        llm_suggestions = details.get("llm_suggestions", {})
        methods = llm_suggestions.get("methods", [])
        llm_reason = llm_suggestions.get("reason", "")
        
        if method is None:
            logger.warning(f"Skipping column '{column}' — No valid imputation method.")
            summary[column] = {
                "chosen_method": None,
                "reason": reason or "No method selected",
                "llm_suggestions": {
                    "methods": methods,
                    "reason": llm_reason
                }
            }
            continue
        
        if column not in df.columns:
            logger.warning(f"Column '{column}' not found in dataset, skipping.")
            summary[column] = {
                "chosen_method": None,
                "reason": "Column not found in dataset",
                "llm_suggestions": {
                    "methods": methods,
                    "reason": llm_reason
                }
            }
            continue
        
        try:
            coerced_flag = False
            series = df[column]
            # If column is numeric-like but stored as object with error tokens, coerce it once
            if (
                method in {"mean", "median", "knn", "iterative"}
                and not pd.api.types.is_numeric_dtype(series)
                and is_mostly_numeric(series)
            ):
                logger.info(
                    f"Coercing column '{column}' to numeric for method '{method}' "
                    "based on numeric-like content."
                )
                df[column] = coerce_numeric_series(series)
                series = df[column]
                coerced_flag = True

            missing_before = series.isnull().sum()
            
            if missing_before == 0:
                logger.debug(f"Column '{column}' has no missing values, skipping.")
                summary[column] = {
                    "chosen_method": method,
                    "reason": "No missing values to impute",
                    "llm_suggestions": {
                        "methods": methods,
                        "reason": llm_reason
                    },
                    "missing_before": 0,
                    "missing_after": 0,
                    "coerced_to_numeric": coerced_flag,
                }
                successful += 1
                continue
            
            # Apply imputation based on method
            if method == "mean":
                imputer = SimpleImputer(strategy="mean")
                df[[column]] = imputer.fit_transform(df[[column]])
                
            elif method == "median":
                imputer = SimpleImputer(strategy="median")
                df[[column]] = imputer.fit_transform(df[[column]])
                
            elif method in ["most_frequent", "mode"]:
                imputer = SimpleImputer(strategy="most_frequent")
                df[[column]] = imputer.fit_transform(df[[column]])
                
            elif method == "constant":
                fill_value = details.get("fill_value", "missing")
                imputer = SimpleImputer(strategy="constant", fill_value=fill_value)
                df[[column]] = imputer.fit_transform(df[[column]])
                
            elif method == "knn":
                # KNN imputation for numeric columns
                if not pd.api.types.is_numeric_dtype(df[column]):
                    raise ValueError(f"KNN imputation requires numeric column, but '{column}' is not numeric")
                
                imputer = KNNImputer(n_neighbors=settings.knn_neighbors)
                df[[column]] = imputer.fit_transform(df[[column]])
                
            elif method == "iterative":
                # Iterative imputation (MICE-like)
                if not pd.api.types.is_numeric_dtype(df[column]):
                    raise ValueError(f"Iterative imputation requires numeric column, but '{column}' is not numeric")
                
                imputer = IterativeImputer(max_iter=10, random_state=42)
                df[[column]] = imputer.fit_transform(df[[column]])
                
            else:
                raise ValueError(f"Unsupported imputation method: {method}")
            
            missing_after = df[column].isnull().sum()
            successful += 1
            
            summary[column] = {
                "chosen_method": method,
                "reason": reason,
                "llm_suggestions": {
                    "methods": methods,
                    "reason": llm_reason
                },
                "missing_before": int(missing_before),
                "missing_after": int(missing_after),
                "imputed_count": int(missing_before - missing_after),
                "coerced_to_numeric": coerced_flag,
            }
            
            # Avoid non-ASCII characters in logs for Windows consoles
            logger.info(
                f"Imputed column '{column}' using {method}: "
                f"{missing_before} -> {missing_after} missing values"
            )
            
        except Exception as e:
            failed += 1
            error_msg = f"Failed to impute column '{column}' with method '{method}': {e}"
            logger.error(error_msg, exc_info=True)
            
            summary[column] = {
                "chosen_method": None,
                "reason": f"Imputation failed: {str(e)}",
                "llm_suggestions": {
                    "methods": methods,
                    "reason": llm_reason
                },
                "error": str(e),
                "coerced_to_numeric": False,
            }
    
    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    
    logger.info(
        f"Imputation complete: {output_path} "
        f"(Processed: {processed}, Successful: {successful}, Failed: {failed})"
    )
    
    if failed > 0:
        raise ImputationError(f"Imputation completed with {failed} failures. Check summary for details.")
