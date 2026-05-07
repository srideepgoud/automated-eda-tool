"""
Centralized error handling utilities.
"""
import logging
from functools import wraps
from typing import Callable, TypeVar, Any
from pathlib import Path

from logger_config import logger

T = TypeVar('T')


def handle_errors(
    log_error: bool = True,
    reraise: bool = True,
    default_return: Any = None
):
    """
    Decorator for consistent error handling.
    
    Args:
        log_error: Whether to log errors
        reraise: Whether to re-raise exceptions
        default_return: Default value to return on error (if not reraising)
    """
    def decorator(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(*args, **kwargs) -> T:
            try:
                return func(*args, **kwargs)
            except FileNotFoundError as e:
                error_msg = f"File not found in {func.__name__}: {e}"
                if log_error:
                    logger.error(error_msg, exc_info=True)
                if reraise:
                    raise
                return default_return
            except ValueError as e:
                error_msg = f"Invalid value in {func.__name__}: {e}"
                if log_error:
                    logger.error(error_msg, exc_info=True)
                if reraise:
                    raise
                return default_return
            except Exception as e:
                error_msg = f"Unexpected error in {func.__name__}: {e}"
                if log_error:
                    logger.error(error_msg, exc_info=True)
                if reraise:
                    raise
                return default_return
        return wrapper
    return decorator


class PipelineError(Exception):
    """Base exception for pipeline errors."""
    pass


class ImputationError(PipelineError):
    """Exception raised during imputation."""
    pass


class LLMError(PipelineError):
    """Exception raised during LLM operations."""
    pass


class ValidationError(PipelineError):
    """Exception raised during validation."""
    pass
