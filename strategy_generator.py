"""
Strategy generator for LLM-guided imputation planning.
"""
from typing import Dict, Any, List
import json

from config import call_llm_json
from logger_config import logger
from error_handler import handle_errors

VALID_IMPUTATION_METHODS: List[str] = [
    "mean", "median", "most_frequent", "constant", "knn", "iterative", "ffill", "bfill"
]


@handle_errors(log_error=True, reraise=True)
def generate_imputation_plan(summary_dict: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Queries LLM to suggest imputation strategies for each column.
    
    Args:
        summary_dict: Dictionary containing dataset summary information
        
    Returns:
        Dictionary mapping column names to imputation strategies:
        {
            "ColumnA": {
                "methods": ["mean", "median"],
                "reason": "ColumnA is numerical with low missing %..."
            },
            ...
        }
    """
    logger.info("Querying LLM for imputation strategy...")

    prompt = f"""
You are an expert data scientist.

You're given a profiling summary of a dataset in JSON format. Based on it, recommend 2–3 valid imputation methods per column.

Strict output format (JSON):
{{
  "ColumnA": {{
    "methods": ["mean", "median"],
    "reason": "ColumnA is numeric with low missing %, so mean and median are robust options."
  }},
  ...
}}

Rules:
- Use only from this approved list: {VALID_IMPUTATION_METHODS}
- Do NOT return invalid suggestions like "Add 'Missing' Category", "zero", or "drop".
- Your reason must be 1–2 lines only.
- Suggestions must reflect data type, % missing, skewness, outliers, and correlation hints if present.

Profiling Summary:
{json.dumps(summary_dict, indent=2)}
"""

    response = call_llm_json(prompt)
    validated = validate_response(response)
    logger.info(f"Generated imputation plan for {len(validated)} columns")
    return validated


def validate_response(response: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Filters and cleans LLM suggestions to ensure only valid method names exist.
    """
    if not isinstance(response, dict):
        raise ValueError("❌ LLM response is not a dictionary.")

    cleaned = {}

    for column, item in response.items():
        methods = item.get("methods", [])
        reason = item.get("reason", "").strip()

        if not isinstance(methods, list) or not reason:
            logger.warning(f"Invalid entry for column {column}. Skipping.")
            continue

        # Normalize and validate methods
        norm_methods = [
            m.strip().lower()
             .replace("_imputer", "")
             .replace("imputer", "")
            for m in methods
        ]

        filtered = [m for m in norm_methods if m in VALID_IMPUTATION_METHODS]

        if filtered:
            cleaned[column] = {
                "methods": filtered,
                "reason": reason
            }
        else:
            logger.warning(f"No valid methods for column '{column}' — LLM suggestions skipped.")

    return cleaned
