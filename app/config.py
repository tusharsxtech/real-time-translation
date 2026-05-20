# """
# config.py — Settings via pydantic-settings (reads from .env)

# VAD_MIN_SILENCE_MS is the most important tuning knob for live captions:
#   - 800ms  → good for natural speech (default)
#   - 500ms  → faster but may cut mid-sentence
#   - 1200ms → safer for slower speakers, more delay before caption commits

# This controls when the ElevenLabs WS connection closes (= billing stops).
# """

# from pydantic_settings import BaseSettings
# from functools import lru_cache


# class Settings(BaseSettings):
#     # ElevenLabs STT
#     elevenlabs_api_key: str = ""
#     elevenlabs_model_id: str = "scribe_v2"
#     elevenlabs_realtime_model_id: str = "scribe_v2"   # stream endpoint also uses scribe_v2

#     # VAD — controls ElevenLabs WS open/close timing
#     vad_threshold: float = 0.40
#     vad_min_speech_ms: int = 150
#     vad_min_silence_ms: int = 800    # 800ms silence → close ElevenLabs WS

#     # Audio ingestion
#     audio_sample_rate: int = 16000
#     audio_channels: int = 1
#     chunk_duration_ms: int = 100
#     max_buffer_seconds: int = 30

#     # Translation
#     translation_max_length: int = 512
#     translation_batch_size: int = 1

#     # Server
#     host: str = "0.0.0.0"
#     port: int = 8000
#     max_ws_connections: int = 50
#     log_level: str = "info"

#     model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


# @lru_cache()
# def get_settings() -> Settings:
#     return Settings()

from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    # Deepgram STT
    deepgram_api_key: str = ""
    deepgram_model: str = "nova-2"
    deepgram_language: str = "en"

    # VAD
    vad_threshold: float = 0.40
    vad_min_speech_ms: int = 150
    vad_min_silence_ms: int = 800

    # Audio
    audio_sample_rate: int = 16000
    audio_channels: int = 1
    chunk_duration_ms: int = 100
    max_buffer_seconds: int = 30

    # Translation
    translation_max_length: int = 512
    translation_batch_size: int = 1

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    max_ws_connections: int = 50
    log_level: str = "info"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()