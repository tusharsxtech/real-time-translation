"""
REST endpoints:

  GET  /health                   — liveness + model status
  GET  /languages                — supported language pairs
  POST /transcribe               — single audio file upload → transcript
  POST /translate                — text + langs → translated text
  POST /pipeline                 — audio file → transcript + translation (one shot)
"""

import io
import time
import logging
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, Depends
from fastapi.responses import JSONResponse

from app.core.translator import registry as translator_registry
from app.models.schemas import HealthResponse, LanguagesResponse, TranslatedChunk
from app.utils.audio import decode_audio, audio_info, AudioFormat
from app.utils.lang_map import SUPPORTED_TARGET_LANGUAGES, LANG_MODEL_MAP

logger = logging.getLogger(__name__)
router = APIRouter()


#  dependency function for time tracking
def track_time():
    start_time = time.perf_counter()
    yield  # The endpoint runs here
    process_time = time.perf_counter() - start_time
    print(f"Dependency Tracked Time: {process_time:.4f}s")

# ─── Health ───────────────────────────────────────────────────────────────────

@router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request):
    """Liveness check. Returns model info and currently loaded translation pairs."""
    transcriber = request.app.state.transcriber
    return HealthResponse(
        status="ok",
        whisper_model=transcriber.model_size,
        device=transcriber.device,
        loaded_translation_pairs=translator_registry.loaded_pairs,
    )


@router.get("/ready", tags=["ops"])
async def ready(request: Request):
    """Readiness check. Returns 503 if Whisper is not yet loaded."""
    transcriber = request.app.state.transcriber
    if not transcriber.is_loaded():
        raise HTTPException(status_code=503, detail="Whisper model not ready")
    return {"status": "ready"}


# ─── Languages ────────────────────────────────────────────────────────────────

@router.get("/languages", response_model=LanguagesResponse, tags=["info"])
async def languages():
    """Return all supported target languages and language pairs."""
    return LanguagesResponse(
        supported_targets=SUPPORTED_TARGET_LANGUAGES,
        auto_detect_sources=True,
    )


@router.get("/languages/pairs", tags=["info"])
async def language_pairs():
    """Return full list of supported (source, target) language pairs."""
    pairs = [
        {"source": src, "target": tgt, "model": model}
        for (src, tgt), model in LANG_MODEL_MAP.items()
    ]
    return {"pairs": pairs, "count": len(pairs)}


# ─── Single file: transcribe only ─────────────────────────────────────────────

@router.post("/transcribe", tags=["pipeline"],dependencies=[Depends(track_time)])
async def transcribe(
    request: Request,
    file: UploadFile = File(..., description="Audio file (wav, mp3, ogg, webm, flac, m4a, raw pcm)"),
    source_language: Optional[str] = Form(default=None, description="ISO-639-1 source language; None=auto-detect"),
    sample_rate: int = Form(default=16000, description="Declared sample rate (only used for raw PCM)"),
    
):
    """
    Upload an audio file and get back the transcription.
    Supports: wav, mp3, ogg/opus, webm, flac, m4a, raw pcm.
    """
    transcriber = request.app.state.transcriber

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    info = audio_info(raw)
    logger.info(f"/transcribe | file={file.filename} | {info}")

    try:
        audio_f32 = decode_audio(raw, target_sr=16000, pcm_input_sr=sample_rate)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio decode error: {e}")

    if len(audio_f32) == 0:
        raise HTTPException(status_code=422, detail="Audio decoded to empty array.")

    try:
        result = await transcriber.atranscribe_segment(
            audio_f32, source_language=source_language
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {e}")

    return {
        "text": result.text,
        "language": result.language,
        "language_probability": round(result.language_probability, 4),
        "duration_seconds": round(len(audio_f32) / 16000, 3),
        "audio_info": info,
    }


# ─── Text-only translation ────────────────────────────────────────────────────

@router.post("/translate", tags=["pipeline"],dependencies=[Depends(track_time)])
async def translate_text(
    text: str = Form(...),
    source_language: str = Form(..., description="ISO-639-1 source language"),
    target_language: str = Form(..., description="ISO-639-1 target language"),
    
):
    """Translate a plain text string from source to target language."""
    if target_language not in SUPPORTED_TARGET_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported target language: {target_language}. "
                   f"Supported: {SUPPORTED_TARGET_LANGUAGES}",
        )
    try:
        translated = await translator_registry.translate_one(
            text=text,
            source_lang=source_language,
            target_lang=target_language,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Translation error: {e}")

    return {
        "original_text": text,
        "translated_text": translated,
        "source_language": source_language,
        "target_language": target_language,
    }


# ─── Full pipeline: audio → transcribe → translate ───────────────────────────

@router.post("/pipeline", response_model=TranslatedChunk, tags=["pipeline"],dependencies=[Depends(track_time)])
async def pipeline(
    request: Request,
    file: UploadFile = File(..., description="Audio file — any supported format"),
    target_language: str = Form(..., description="ISO-639-1 target language"),
    source_language: Optional[str] = Form(default=None, description="None = auto-detect"),
    sample_rate: int = Form(default=16000),
    
):
    """
    Full pipeline in one HTTP call:
      audio file → decode → transcribe (Whisper) → translate (MarianMT)
    Returns TranslatedChunk JSON.
    """
    transcriber = request.app.state.transcriber

    if target_language not in SUPPORTED_TARGET_LANGUAGES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported target language: {target_language}",
        )

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file.")

    # Decode
    try:
        audio_f32 = decode_audio(raw, target_sr=16000, pcm_input_sr=sample_rate)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Audio decode error: {e}")

    # Transcribe
    try:
        transcript = await transcriber.atranscribe_segment(
            audio_f32, source_language=source_language
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription error: {e}")

    if not transcript.text.strip():
        raise HTTPException(status_code=422, detail="No speech detected in audio.")

    # Translate
    try:
        translated = await translator_registry.translate_one(
            text=transcript.text,
            source_lang=transcript.language,
            target_lang=target_language,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("PIPELINE FAILED")
        raise HTTPException(status_code=500, detail=f"Translation error: {e}")

    duration = len(audio_f32) / 16000
    return TranslatedChunk(
        original_text=transcript.text,
        translated_text=translated,
        source_language=transcript.language,
        target_language=target_language,
        start_time=0.0,
        end_time=round(duration, 3),
        is_partial=False,
    )



