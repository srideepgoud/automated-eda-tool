# user_override.py

def apply_user_overrides(hypotheses: dict, overrides: dict) -> dict:
    """
    Merge user-selected methods with evaluator hypotheses.

    Args:
        hypotheses: dict from LLM with methods and reasons
        overrides: dict {column: selected_method or None/"skip"}

    Returns:
        dict with merged plan
    """
    merged_plan = {}
    for col, suggestion in hypotheses.items():
        chosen = overrides.get(col)

        if chosen == "skip":  # User chose not to impute
            merged_plan[col] = {
                "chosen_method": None,
                "reason": f"User chose to skip imputation. (LLM suggested: {suggestion['methods']})",
                "llm_suggestions": suggestion["methods"],
                "skip": True
            }

        elif chosen:  # User picked a method
            merged_plan[col] = {
                "chosen_method": chosen,
                "reason": f"User selected '{chosen}'. (LLM suggested: {suggestion['methods']})",
                "llm_suggestions": suggestion["methods"],
                "skip": False
            }

        else:  # Evaluator will decide
            merged_plan[col] = {
                **suggestion,
                "skip": False
            }

    return merged_plan
