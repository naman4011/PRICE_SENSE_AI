"""Health check endpoint"""

from fastapi import APIRouter
from datetime import datetime
from app.core.config import settings

router = APIRouter()


@router.get("/health", summary="Health check")
async def health():
    # Test Groq API connectivity
    groq_status = "unknown"
    if settings.GROQ_API_KEY:
        try:
            from groq import Groq
            client = Groq(api_key=settings.GROQ_API_KEY)
            client.models.list()
            groq_status = "connected"
        except Exception as e:
            groq_status = f"error — {str(e)[:80]}"
    else:
        groq_status = "no API key configured — set GROQ_API_KEY in .env"

    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "llm_provider": "Groq",
        "llm_model": settings.GROQ_MODEL,
        "groq_api": groq_status,
    }


@router.get("/", summary="Root")
async def root():
    return {
        "message": "PriceSense AI API",
        "llm": f"Groq / {settings.GROQ_MODEL}",
        "docs": "/docs",
        "health": "/health",
        "version": settings.APP_VERSION,
    }
