"""
Profiling module for generating comprehensive dataset reports.
"""
from pathlib import Path
from typing import Optional
import pandas as pd
import json
import warnings
from ydata_profiling import ProfileReport

from file_utils import safe_read_csv
from logger_config import logger
from error_handler import handle_errors


@handle_errors(log_error=True, reraise=True)
def generate_profile(
    input_csv: str | Path,
    json_out: str | Path,
    html_out: Optional[str | Path] = None
) -> None:
    """
    Generates a profiling report (JSON + HTML) for a CSV dataset.
    Uses ydata-profiling to extract dataset insights.
    
    Args:
        input_csv: Path to input CSV file
        json_out: Path to save JSON profile
        html_out: Optional path to save HTML profile (auto-generated if None)
    """
    input_path = Path(input_csv)
    json_path = Path(json_out)
    
    if html_out:
        html_path = Path(html_out)
    else:
        html_path = json_path.with_suffix(".html")
    
    logger.info(f"Generating profile for {input_path}")
    
    # Use safe_read_csv for encoding handling
    df = safe_read_csv(input_path)

    # Suppress ydata-profiling warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        profile = ProfileReport(
            df,
            title="Dataset Profiling Report",
            explorative=True,
            correlations={"auto": {"calculate": False}}  # disable heavy correlation calc
        )

    # Ensure output directories exist
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)

    # Save HTML profiling report
    profile.to_file(str(html_path))

    # Save JSON structure
    profile_dict = json.loads(profile.to_json())
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(profile_dict, f, indent=2, ensure_ascii=False)

    logger.info(f"Profiling complete: {json_path} and {html_path} created.")
