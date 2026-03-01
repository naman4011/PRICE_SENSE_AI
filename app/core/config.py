"""
Configuration — loads from environment variables / .env file
"""

from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    # App
    APP_NAME: str = "PriceSense AI"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Groq (Llama 3)
    GROQ_API_KEY: str = ""                           # Set in .env
    GROQ_MODEL: str = "llama3-70b-8192"             # Best quality Groq model
    GROQ_MAX_TOKENS: int = 2048
    GROQ_TEMPERATURE: float = 0.3                   # Lower = more deterministic analysis

    # CORS
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5500",  # Live Server (VS Code)
        "*",                       # For demo — restrict in production
    ]

    # Simulation defaults (used when real POS data unavailable)
    DEFAULT_ELASTICITY: float = -1.8
    DEFAULT_CANNIBALIZATION_RATE: float = 0.20

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
