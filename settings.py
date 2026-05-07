"""
Application settings with validation using Pydantic.
"""
from pathlib import Path
from typing import Literal, Optional
from pydantic_settings import BaseSettings
from pydantic import Field, validator


class Settings(BaseSettings):
    """Application settings with validation."""
    
    # API Configuration
    gemini_api_key: str = Field(..., description="Gemini API key")
    gemini_model: str = Field(
        default="gemini-2.5-flash",
        description="Gemini model name"
    )
    
    # Paths
    input_file: Optional[Path] = Field(
        default=None,
        description="Default input file path"
    )
    output_dir: Path = Field(
        default=Path("output"),
        description="Output directory"
    )
    uploads_dir: Path = Field(
        default=Path("uploads"),
        description="Uploads directory"
    )
    logs_dir: Path = Field(
        default=Path("logs"),
        description="Logs directory"
    )
    
    # Pipeline Configuration
    holdout_fraction: float = Field(
        default=0.1,
        ge=0.01,
        le=0.5,
        description="Fraction of data to hold out for evaluation"
    )
    sample_size: int = Field(
        default=50,
        ge=10,
        le=1000,
        description="Sample size for lean profiling"
    )
    knn_neighbors: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of neighbors for KNN imputation"
    )
    
    # LLM Configuration
    llm_max_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum retry attempts for LLM calls"
    )
    llm_retry_delay: float = Field(
        default=2.0,
        ge=0.5,
        description="Initial retry delay in seconds"
    )
    llm_timeout: int = Field(
        default=60,
        ge=10,
        description="LLM API timeout in seconds"
    )
    
    # Logging
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = Field(
        default="INFO",
        description="Logging level"
    )
    log_file: Optional[Path] = Field(
        default=None,
        description="Log file path (optional)"
    )
    
    @validator("output_dir", "uploads_dir", "logs_dir", pre=True)
    def create_directories(cls, v):
        """Create directories if they don't exist."""
        if isinstance(v, str):
            path = Path(v)
        else:
            path = v
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    @validator("input_file", pre=True)
    def validate_input_file(cls, v):
        """Validate input file path."""
        if v is None:
            return None
        if isinstance(v, str):
            path = Path(v)
        else:
            path = v
        if path.exists() and not path.is_file():
            raise ValueError(f"Input path exists but is not a file: {path}")
        return path
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
        extra = "ignore"


# Global settings instance
settings = Settings()
