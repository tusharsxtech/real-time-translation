from pydantic import BaseModel, Field
from typing import Optional


class TranscriptChunk(BaseModel):
    """Raw transcription output from Whisper for one speech segment."""
    text: str
    language: str                        # ISO 639-1 detected by Whisper
    language_probability: float = Field(ge=0.0, le=1.0)
    start_time: float                    # seconds from stream start
    end_time: float
    is_partial: bool = False             # True while segment still building


class TranslatedChunk(BaseModel):
    """Final output emitted to the WebSocket / SSE client."""
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    start_time: float
    end_time: float
    is_partial: bool = False


class StreamConfig(BaseModel):
    """Query params / initial handshake for a streaming session."""
    target_language: str = "en"
    source_language: Optional[str] = None   # None = auto-detect
    sample_rate: int = 16000
    encoding: str = "pcm_s16le"             # raw signed 16-bit LE PCM


class HealthResponse(BaseModel):
    status: str
    whisper_model: str
    device: str
    loaded_translation_pairs: list[str]


class LanguagesResponse(BaseModel):
    supported_targets: list[str]
    auto_detect_sources: bool = True