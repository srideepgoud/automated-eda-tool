"""
LLM client with retry logic and proper error handling.
"""
import json
import time
from typing import Dict, Any, Optional
import google.generativeai as genai
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)

from settings import settings
from logger_config import logger
from error_handler import LLMError, handle_errors


# Configure Gemini
genai.configure(api_key=settings.gemini_api_key)
model = genai.GenerativeModel(settings.gemini_model)


def _extract_json_from_text(text: str) -> Dict[str, Any]:
    """
    Extract JSON from LLM response text.
    
    Args:
        text: Response text from LLM
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        ValueError: If no valid JSON found
    """
    json_start = text.find("{")
    json_end = text.rfind("}")
    
    if json_start == -1 or json_end == -1:
        raise ValueError(f"LLM response did not contain valid JSON:\n{text[:500]}")
    
    json_string = text[json_start:json_end + 1]
    
    try:
        return json.loads(json_string)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse JSON: {e}\nJSON string: {json_string[:200]}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception,)),
    reraise=True
)
@handle_errors(log_error=True, reraise=True)
def call_llm_json(prompt: str) -> Dict[str, Any]:
    """
    Sends a prompt to Gemini and parses STRICT JSON responses.
    Includes retry logic and proper error handling.
    
    Args:
        prompt: Prompt to send to LLM
        
    Returns:
        Parsed JSON dictionary
        
    Raises:
        LLMError: If LLM call fails after retries
        ValueError: If response is not valid JSON
    """
    try:
        logger.debug(f"Calling LLM with JSON prompt (length: {len(prompt)})")
        response = model.generate_content(
            prompt,
            generation_config={
                "temperature": 0.1,  # Lower temperature for more consistent JSON
            }
        )
        
        if not response or not response.text:
            raise LLMError("Gemini returned empty response")
        
        result = _extract_json_from_text(response.text)
        logger.debug("Successfully parsed JSON response")
        return result
        
    except Exception as e:
        logger.error(f"LLM JSON call failed: {e}")
        if isinstance(e, LLMError):
            raise
        raise LLMError(f"Failed to get JSON response from LLM: {e}") from e


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((Exception,)),
    reraise=True
)
@handle_errors(log_error=True, reraise=True)
def call_llm_text(prompt: str) -> str:
    """
    Sends a prompt to Gemini and returns plain text.
    Includes retry logic and proper error handling.
    
    Args:
        prompt: Prompt to send to LLM
        
    Returns:
        Response text from LLM
        
    Raises:
        LLMError: If LLM call fails after retries
    """
    try:
        logger.debug(f"Calling LLM with text prompt (length: {len(prompt)})")
        response = model.generate_content(prompt)
        
        if not response or not response.text:
            raise LLMError("Gemini returned empty text response")
        
        text = response.text.strip()
        logger.debug(f"Successfully received text response (length: {len(text)})")
        return text
        
    except Exception as e:
        logger.error(f"LLM text call failed: {e}")
        if isinstance(e, LLMError):
            raise
        raise LLMError(f"Failed to get text response from LLM: {e}") from e
