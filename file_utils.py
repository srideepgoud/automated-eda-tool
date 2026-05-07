"""
File utilities with improved encoding detection.
"""
import chardet
import pandas as pd
from pathlib import Path
from typing import Optional

from logger_config import logger
from error_handler import handle_errors, ValidationError


@handle_errors(log_error=True, reraise=True)
def detect_encoding(file_path: Path, sample_size: int = 10000) -> str:
    """
    Detect file encoding using chardet.
    
    Args:
        file_path: Path to file
        sample_size: Number of bytes to sample for detection
        
    Returns:
        Detected encoding name
    """
    with open(file_path, 'rb') as f:
        sample = f.read(sample_size)
    
    result = chardet.detect(sample)
    encoding = result.get('encoding', 'utf-8')
    confidence = result.get('confidence', 0.0)
    
    logger.debug(f"Detected encoding: {encoding} (confidence: {confidence:.2f})")
    
    if confidence < 0.7:
        logger.warning(f"Low confidence encoding detection ({confidence:.2f}), defaulting to utf-8")
        return 'utf-8'
    
    return encoding


@handle_errors(log_error=True, reraise=True)
def safe_read_csv(
    file_path: Path | str,
    encoding: Optional[str] = None,
    fallback_encodings: Optional[list[str]] = None
) -> pd.DataFrame:
    """
    Safely read CSV file with automatic encoding detection.
    
    Args:
        file_path: Path to CSV file
        encoding: Explicit encoding to use (if None, will auto-detect)
        fallback_encodings: List of encodings to try if auto-detection fails
        
    Returns:
        Loaded DataFrame
        
    Raises:
        FileNotFoundError: If file doesn't exist
        ValueError: If file cannot be read with any encoding
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    if fallback_encodings is None:
        fallback_encodings = ['utf-8', 'latin1', 'cp1252', 'iso-8859-1']
    
    # Try explicit encoding first
    if encoding:
        try:
            logger.debug(f"Attempting to read {file_path} with encoding: {encoding}")
            return pd.read_csv(file_path, encoding=encoding)
        except (UnicodeDecodeError, LookupError) as e:
            logger.warning(f"Failed to read with {encoding}: {e}")
    
    # Auto-detect encoding
    try:
        detected_encoding = detect_encoding(file_path)
        logger.info(f"Reading {file_path} with detected encoding: {detected_encoding}")
        return pd.read_csv(file_path, encoding=detected_encoding)
    except Exception as e:
        logger.warning(f"Auto-detection failed: {e}, trying fallback encodings")
    
    # Try fallback encodings
    for enc in fallback_encodings:
        try:
            logger.debug(f"Trying fallback encoding: {enc}")
            return pd.read_csv(file_path, encoding=enc)
        except (UnicodeDecodeError, LookupError):
            continue
    
    raise ValueError(
        f"Could not read {file_path} with any encoding. "
        f"Tried: {detected_encoding if 'detected_encoding' in locals() else 'auto'}, "
        f"{', '.join(fallback_encodings)}"
    )
