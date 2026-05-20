"""
main.py — FastAPI application entry point.

Lifespan:
  startup  → init ElevenLabs transcriber, pre-warm common translation pairs
  shutdown → clean up model registry

Routes:
  /ws/stream/{target_lang}  — WebSocket streaming endpoint
  /health, /ready           — ops
  /languages, /languages/pairs — info
  /transcribe, /translate, /pipeline — REST
"""

import logging
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.api.websocket import router as ws_router
from app.api.rest import router as rest_router
from app.core.transcriber import ElevenLabsTranscriber
from app.core.translator import registry as translator_registry

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── Lifespan ─────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: init ElevenLabs transcriber + pre-warm translation models."""
    import asyncio
    settings = get_settings()
    logger.info("=== Audio Translate Service starting ===")

    # 1. Init ElevenLabs transcriber (no local model to load — just validates API key)
    transcriber = ElevenLabsTranscriber(
         api_key=settings.deepgram_api_key,
         model_id=settings.deepgram_model,
         realtime_model_id=settings.deepgram_model,
    )
    await asyncio.to_thread(transcriber.load)
    app.state.transcriber = transcriber

    # 2. Pre-warm common translation pairs (en↔hi, en↔fr, en↔de, en↔es)
    common_pairs = [("en", "hi"), ("en", "fr"), ("en", "de"), ("en", "es"),
                    ("hi", "en"), ("fr", "en"), ("de", "en"), ("es", "en")]
    logger.info("Pre-warming common translation models...")
    await translator_registry.preload(common_pairs)

    logger.info("=== All models ready. Accepting requests. ===")
    yield

    logger.info("=== Audio Translate Service shutting down ===")


# ─── App ──────────────────────────────────────────────────────────────────────

def create_app() -> FastAPI:
    settings = get_settings()

    app = FastAPI(
        title="Audio Transcribe & Translate Service",
        description=(
            "Real-time audio → transcription → translation microservice.\n\n"
            "**WebSocket** `/ws/stream/{target_lang}` for live streaming.\n"
            "**REST** `/pipeline` for single file upload."
        ),
        version="1.0.0",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(ws_router, tags=["streaming"])
    app.include_router(rest_router, tags=["pipeline"])

    @app.get("/", include_in_schema=False)
    async def root():
        return {
            "service": "audio-translate-service",
            "version": "1.0.0",
            "docs": "/docs",
            "websocket": "/ws/stream/{target_lang}",
        }

    return app


app = create_app()


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        reload=False,
        ws_ping_interval=20,
        ws_ping_timeout=30,
    )