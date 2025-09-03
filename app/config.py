"""
Configuration management using Pydantic settings.
Handles environment variables, defaults, and validation.
"""

import os
from pathlib import Path
from typing import Optional, List
from pydantic import BaseSettings, Field, validator


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Data and Storage
    data_dir: Path = Field(default="./data", description="Base data directory")
    chroma_dir: Path = Field(default="./data/chroma", description="ChromaDB storage directory")
    db_url: Optional[str] = Field(default=None, description="PostgreSQL connection string")
    
    # LLM Configuration
    ollama_url: str = Field(default="http://localhost:11434", description="Ollama server URL")
    llm_model: str = Field(default="llama3.1", description="LLM model name")
    
    # Observability
    observability: bool = Field(default=False, description="Enable Langfuse observability")
    langfuse_public_key: Optional[str] = Field(default=None, description="Langfuse public key")
    langfuse_secret_key: Optional[str] = Field(default=None, description="Langfuse secret key")
    langfuse_host: str = Field(default="https://cloud.langfuse.com", description="Langfuse host")
    
    # Security
    redact_pii: bool = Field(default=True, description="Redact PII from logs")
    log_level: str = Field(default="INFO", description="Logging level")
    
    # API Configuration
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    ui_port: int = Field(default=8501, description="UI port")
    
    # Policy Thresholds
    min_income_threshold: float = Field(default=2000.0, description="Minimum income threshold")
    max_debt_to_income: float = Field(default=0.4, description="Maximum debt-to-income ratio")
    min_household_size: int = Field(default=1, description="Minimum household size")
    approval_confidence_threshold: float = Field(default=0.8, description="Approval confidence threshold")
    decision_probability_threshold: float = Field(default=0.8, description="Decision probability threshold")
    
    # OCR Configuration
    ocr_engine: str = Field(default="pytesseract", description="OCR engine (pytesseract or paddleocr)")
    tesseract_path: Optional[str] = Field(default=None, description="Tesseract executable path")
    
    # Model Configuration
    model_path: Path = Field(default="./data/model/model.joblib", description="Trained model path")
    retrain_model: bool = Field(default=False, description="Retrain model on startup")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False
    
    @validator('data_dir', 'chroma_dir', 'model_path')
    def resolve_paths(cls, v):
        """Resolve relative paths to absolute paths."""
        if isinstance(v, str):
            v = Path(v)
        return v.resolve()
    
    @validator('log_level')
    def validate_log_level(cls, v):
        """Validate log level."""
        valid_levels = ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']
        if v.upper() not in valid_levels:
            raise ValueError(f"Log level must be one of {valid_levels}")
        return v.upper()
    
    def ensure_directories(self) -> None:
        """Ensure all required directories exist."""
        directories = [
            self.data_dir,
            self.chroma_dir,
            self.data_dir / "sample" / "mock_inputs",
            self.model_path.parent
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    @property
    def has_database(self) -> bool:
        """Check if database is configured."""
        return self.db_url is not None and self.db_url.strip() != ""
    
    @property
    def has_langfuse(self) -> bool:
        """Check if Langfuse is properly configured."""
        return (
            self.observability and 
            self.langfuse_public_key and 
            self.langfuse_secret_key
        )


# Global settings instance
settings = Settings()

# Ensure directories exist on import
settings.ensure_directories()


# Policy constants for easy access
class PolicyConstants:
    """Policy constants and thresholds."""
    
    # Income thresholds (AED)
    MIN_INCOME_THRESHOLD = settings.min_income_threshold
    MAX_INCOME_THRESHOLD = 50000.0
    
    # Debt-to-income ratios
    MAX_DEBT_TO_INCOME = settings.max_debt_to_income
    CRITICAL_DTI_THRESHOLD = 0.6
    
    # Household size
    MIN_HOUSEHOLD_SIZE = settings.min_household_size
    MAX_HOUSEHOLD_SIZE = 10
    
    # Employment stability (months)
    MIN_EMPLOYMENT_DURATION = 6
    STABLE_EMPLOYMENT_DURATION = 24
    
    # Decision thresholds
    APPROVAL_CONFIDENCE_THRESHOLD = settings.approval_confidence_threshold
    DECISION_PROBABILITY_THRESHOLD = settings.decision_probability_threshold
    MANUAL_REVIEW_THRESHOLD = 0.7
    
    # Feature weights for ML model
    FEATURE_WEIGHTS = {
        'monthly_income': 0.3,
        'household_size': 0.2,
        'debt_to_income': 0.25,
        'employment_stability': 0.15,
        'validation_confidence': 0.1
    }


# PII patterns for redaction
PII_PATTERNS = [
    r'\b\d{3}-\d{2}-\d{4}\b',  # SSN
    r'\b[A-Z]{2}\d{7}\b',      # Emirates ID
    r'\b\d{4}\s?\d{4}\s?\d{4}\s?\d{4}\b',  # Credit card
    r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',  # Email
    r'\b\d{3}-\d{3}-\d{4}\b',  # Phone
    r'\b\d{1,5}\s[A-Za-z\s]+(?:Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Lane|Ln|Boulevard|Blvd)\b',  # Address
]
