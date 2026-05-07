import json

import pandas as pd

from config import call_llm_json
from data_utils import is_mostly_numeric
from logger_config import logger


def suggest_analytics(csv_path: str, output_path: str = "output/visual_plan.json") -> dict:
    """
    Sends a dataset summary to the LLM and gets a recommended set of visualizations.
    Saves the plan to output_path and returns the dict.
    """
    df = pd.read_csv(csv_path)

    # Basic summary for LLM
    summary = {
        "columns": list(df.columns),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "n_missing": df.isnull().sum().to_dict(),
        "n_unique": df.nunique().to_dict(),
    }

    # Additional hints: which columns are numeric-like even if stored as object
    numeric_like = {
        col: bool(is_mostly_numeric(df[col]))
        for col in df.columns
    }
    summary["numeric_like"] = numeric_like

    prompt = f"""
You are a senior data analyst.

You're given a dataset summary in JSON format. Suggest helpful visualizations to understand the data. Use the data types, missing value counts, and uniqueness to choose relevant plots.

✅ Required Output Format:
Return STRICTLY valid JSON in this format:
{{
  "plots": [
    {{
      "type": "histogram" | "bar" | "scatter" | "box",
      "columns": ["col1"] or ["col1", "col2"],
      "reason": "Why this plot helps explore the data"
    }},
    ...
  ]
}}

✅ Instructions:
- For numeric columns: suggest histograms, box plots, or scatter plots if there's a second numeric column.
- For categorical columns: suggest bar plots showing value counts.
- For mixed-type: suggest box or bar plots with category vs numeric.
- Avoid pie charts or maps.
- Don't use more than 2 columns per plot.
- Keep reasons short but insightful.

📦 Dataset Summary:
{json.dumps(summary, indent=2)}
"""

    try:
        response = call_llm_json(prompt)
        if not isinstance(response, dict) or "plots" not in response:
            raise ValueError("LLM returned invalid format.")

        # Post-process plots: drop numeric plots for clearly non-numeric columns
        cleaned_plots = []
        for plot in response.get("plots", []):
            plot_type = plot.get("type")
            columns = plot.get("columns", [])

            if plot_type in {"histogram", "box", "scatter"}:
                # All involved columns should be numeric-like
                if not columns or not all(numeric_like.get(col, False) for col in columns):
                    logger.warning(
                        f"Skipping {plot_type} plot for non-numeric columns: {columns}"
                    )
                    continue

            cleaned_plots.append(plot)

        cleaned_response = {"plots": cleaned_plots}
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(cleaned_response, f, indent=2, ensure_ascii=False)
        return cleaned_response

    except Exception as e:
        logger.error(f"Failed to generate visual plan: {e}", exc_info=True)
        fallback = {"plots": []}
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(fallback, f, indent=2)
        return fallback
