"""
Summarizer module for extracting missing data information.
"""
from pathlib import Path
from typing import Dict, Any
import json

from logger_config import logger
from error_handler import handle_errors


@handle_errors(log_error=True, reraise=True)
def extract_missing_data_info(profile_json_path: str | Path) -> Dict[str, Any]:
    """
    Extracts missing data info from a lean profile JSON.
    Returns a summary dict usable by the LLM.
    
    Args:
        profile_json_path: Path to lean profile JSON file
        
    Returns:
        Summary dictionary with shape, missing, unique, and numeric_stats
        
    Raises:
        FileNotFoundError: If profile file doesn't exist
        ValueError: If profile file is invalid
    """
    path = Path(profile_json_path)
    if not path.exists():
        raise FileNotFoundError(f"Profile file not found: {path}")
    
    logger.debug(f"Extracting missing data info from {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    summary: Dict[str, Any] = {
        "shape": data.get("shape", {}),
        "missing": data.get("missing_top", {}),
        "unique": data.get("unique_top", {}),
        "numeric_stats": data.get("numeric_stats", {})
    }

    return summary
