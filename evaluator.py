"""
Imputation strategy evaluator with improved metrics and error handling.
"""
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    accuracy_score,
    f1_score,
)
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import LabelEncoder

from settings import settings
from logger_config import logger
from error_handler import handle_errors
from data_utils import is_mostly_numeric, coerce_numeric_series


@handle_errors(log_error=True, reraise=True)
def find_best_imputation_plan(
    df: pd.DataFrame,
    hypotheses_plan: Dict[str, Dict[str, Any]],
    holdout_frac: Optional[float] = None
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate imputation methods and select the best one for each column.
    
    Args:
        df: Input DataFrame
        hypotheses_plan: LLM-generated imputation plan
        holdout_frac: Fraction of data to hold out for evaluation
        
    Returns:
        Final imputation plan with best methods selected
    """
    if holdout_frac is None:
        holdout_frac = settings.holdout_fraction
    
    final_plan: Dict[str, Dict[str, Any]] = {}
    logger.info(f"Evaluating imputation strategies for {len(hypotheses_plan)} columns")
    
    for column, info in hypotheses_plan.items():
        if column not in df.columns:
            logger.warning(f"Column '{column}' not in DataFrame, skipping evaluation")
            continue
            
        suggestions = info.get("methods", [])
        reason_from_llm = info.get("reason", "No reason provided.")
        original_series = df[column]

        # Detect numeric-like columns even if dtype is object due to "ERROR"/"UNKNOWN" etc.
        numeric_like = is_mostly_numeric(original_series)
        if numeric_like and not pd.api.types.is_numeric_dtype(original_series):
            series = coerce_numeric_series(original_series)
        else:
            series = original_series

        col_type = "numeric" if numeric_like or pd.api.types.is_numeric_dtype(series) else "categorical"

        # Skip columns without missing
        if series.isnull().sum() == 0:
            final_plan[column] = {
                "chosen_method": None,
                "reason": "No missing values.",
                "llm_suggestions": {
                    "methods": suggestions,
                    "reason": reason_from_llm
                }
            }
            continue

        known = series.dropna()
        min_required = max(5, int(len(known) * holdout_frac) + 1)
        
        if len(known) < min_required:
            final_plan[column] = {
                "chosen_method": None,
                "reason": f"Not enough known values ({len(known)}) to evaluate imputation (minimum: {min_required}).",
                "llm_suggestions": {
                    "methods": suggestions,
                    "reason": reason_from_llm
                }
            }
            continue

        # Create holdout set
        holdout_size = max(1, int(len(known) * holdout_frac))
        holdout_indices = known.sample(n=min(holdout_size, len(known)), random_state=42).index
        ground_truth = known.loc[holdout_indices]
        masked_series = series.copy()
        masked_series.loc[holdout_indices] = np.nan

        best_score: Optional[float] = None
        best_method: Optional[str] = None
        method_scores: Dict[str, Any] = {}

        logger.debug(f"Evaluating {len(suggestions)} methods for column '{column}'")

        for method in suggestions:
            try:
                temp_df = df.copy()
                temp_df[column] = masked_series

                # Create appropriate imputer
                if method == "mean":
                    imputer = SimpleImputer(strategy="mean")
                elif method == "median":
                    imputer = SimpleImputer(strategy="median")
                elif method in ["most_frequent", "mode"]:
                    imputer = SimpleImputer(strategy="most_frequent")
                elif method == "constant":
                    imputer = SimpleImputer(strategy="constant", fill_value="missing")
                elif method == "knn":
                    if not pd.api.types.is_numeric_dtype(series):
                        method_scores[method] = "Error: KNN requires numeric-like data"
                        continue
                    imputer = KNNImputer(n_neighbors=settings.knn_neighbors)
                else:
                    method_scores[method] = "Error: Unsupported method"
                    continue

                # Apply imputation
                if method == "knn":
                    # KNN needs numeric data
                    numeric_cols = temp_df.select_dtypes(include=[np.number]).columns
                    if column not in numeric_cols:
                        method_scores[method] = "Error: Column not numeric"
                        continue
                    temp_numeric = temp_df[numeric_cols]
                    imputed_array = imputer.fit_transform(temp_numeric)
                    col_idx = list(numeric_cols).index(column)
                    imputed_col = pd.Series(
                        imputed_array[:, col_idx],
                        index=temp_df.index
                    )
                else:
                    imputed_col = pd.Series(
                        imputer.fit_transform(temp_df[[column]]).flatten(),
                        index=temp_df.index
                    )

                predicted = imputed_col.loc[holdout_indices]

                # Calculate appropriate metrics
                if col_type == "numeric":
                    mse = mean_squared_error(ground_truth, predicted)
                    mae = mean_absolute_error(ground_truth, predicted)
                    r2 = r2_score(ground_truth, predicted)
                    # Use negative MSE as score (lower is better, so negate)
                    score = -mse
                    method_scores[method] = {
                        "score": round(score, 4),
                        "mse": round(mse, 4),
                        "mae": round(mae, 4),
                        "r2": round(r2, 4)
                    }
                else:
                    le = LabelEncoder()
                    # Handle potential unseen labels
                    all_labels = pd.concat([ground_truth, predicted]).astype(str).unique()
                    le.fit(all_labels)
                    y_true = le.transform(ground_truth.astype(str))
                    y_pred = le.transform(predicted.astype(str))
                    accuracy = accuracy_score(y_true, y_pred)
                    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
                    score = accuracy
                    method_scores[method] = {
                        "score": round(score, 4),
                        "accuracy": round(accuracy, 4),
                        "f1": round(f1, 4)
                    }

                if best_score is None or score > best_score:
                    best_score = score
                    best_method = method

            except Exception as e:
                error_msg = str(e)
                logger.warning(f"Error evaluating method '{method}' for column '{column}': {error_msg}")
                method_scores[method] = f"Error: {error_msg}"

        final_plan[column] = {
            "chosen_method": best_method,
            "reason": (
                f"Chosen based on empirical evaluation "
                f"(score: {round(best_score, 4) if best_method and best_score else 'N/A'})"
            ),
            "llm_suggestions": {
                "methods": suggestions,
                "reason": reason_from_llm
            },
            "method_scores": method_scores
        }
        
        if best_method:
            logger.info(f"Best method for '{column}': {best_method} (score: {best_score:.4f})")

    return final_plan
