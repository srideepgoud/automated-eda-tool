# eda_summary.py
import json
import os
from datetime import datetime
from config import call_llm_text
from logger_config import logger

LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

def log_gemini_interaction(phase: str, prompt: str, response: str, error: str = None):
    """
    Save Gemini prompt/response logs for debugging and audit.
    """
    log_entry = {
        "timestamp": datetime.utcnow().isoformat(),
        "phase": phase,
        "prompt": prompt,
        "response": response,
        "error": error
    }
    log_file = os.path.join(LOG_DIR, f"gemini_{phase}_log.jsonl")
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")


def generate_eda_summary_with_context(lean_profile: str, sample_rows: str, user_context: str, output_txt: str):
    """
    Generate an executive-friendly EDA summary using lean profile, sample rows, and user-provided context.
    """
    try:
        with open(lean_profile, "r", encoding="utf-8") as f:
            lean = json.load(f)
        with open(sample_rows, "r", encoding="utf-8") as f:
            rows = json.load(f)

        compact_summary = {
            "user_context": user_context,
            "profile": lean,
            "sample_rows": rows
        }

        prompt = f"""
You are a senior business data analyst.

The user has described the dataset as follows:
"{user_context}"

Here is the dataset summary (lean profile, with quality metrics, correlations, and any time columns)
and some sample rows:
{json.dumps(compact_summary, indent=2)}

Write a **clear, executive-level EDA summary**:
- Start with a concise dataset overview (rows, columns, key column types)
- Summarize **data quality**, using the column quality scores and missingness
- Highlight **segment-level insights** for important categorical columns (items, locations, payment methods, etc.)
- Describe **key relationships and drivers** between numeric variables (using the correlations summary)
- If time columns are present, summarize **temporal patterns** (trends, seasonality, peaks)
- Call out any notable **anomalies or outliers** that might affect decisions
- Tie insights back explicitly to the **business context provided by the user**
- Provide 3–5 concrete, prioritized recommendations for decision makers
- Keep it simple, concise, and executive-friendly (aim for 4–7 short sections)
"""

        try:
            response = call_llm_text(prompt)
            result = getattr(response, "text", str(response))
            log_gemini_interaction("eda_summary", prompt, result)
        except Exception as e:
            log_gemini_interaction("eda_summary", prompt, "", error=str(e))
            raise

        if not result.strip():
            raise ValueError("Gemini returned an empty response")

        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(result.strip())

        # Use logger instead of printing Unicode symbols to avoid encoding issues on Windows
        logger.info(f"Business EDA summary saved to {output_txt}")

    except Exception as e:
        logger.error(f"EDA summary generation failed: {e}")
        fallback = (
            "Automated EDA summary could not be generated due to LLM or profile error. "
            "Please check Gemini logs in /logs for details."
        )
        with open(output_txt, "w", encoding="utf-8") as f:
            f.write(fallback)
