"""
transcriber.py — ElevenLabs Scribe v2 STT

Two separate code paths:

  REST endpoints (/transcribe, /pipeline):
    → ElevenLabs HTTP API  POST /v1/speech-to-text
    → Accepts full audio file, returns transcript in one shot

  WebSocket streaming (/ws/stream/):
    → ElevenLabs Realtime WebSocket  wss://api.elevenlabs.io/v1/speech-to-text/stream
    → ONE persistent WS per speech segment (open on SPEECH_START, close on SPEECH_END)
    → Audio chunks streamed in while speaking; partial + final results come back live
    → close() tears down connection — called by VAD when silence detected

KEY DESIGN RULE:
  Do NOT open a new ElevenLabs WS per-chunk or per-partial-emit.
  One WS for the entire speech segment. That's how you get real-time captions.

ElevenLabs Realtime WS protocol:
  open:   wss://api.elevenlabs.io/v1/speech-to-text/stream?model_id=...
  send:   {"type": "audio_event", "audio_base64": "<pcm_s16le_b64>"}
  send:   {"type": "audio_event", "audio_base64": "<eof_signal>"}  ← empty to flush
  recv:   {"type": "interim_result", "transcript": {"text": "...", "is_final": false}}
  recv:   {"type": "final_result",   "transcript": {"text": "...", "is_final": true}}
  recv:   {"type": "session_ended"}
"""

import asyncio
import base64
import json
import logging
from dataclasses import dataclass
from typing import AsyncGenerator, Optional, Callable

import httpx
import numpy as np
import websockets
from websockets.exceptions import ConnectionClosed

logger = logging.getLogger(__name__)

ELEVENLABS_STT_HTTP_URL    = "https://api.elevenlabs.io/v1/speech-to-text"
ELEVENLABS_STT_STREAM_URL  = "wss://api.elevenlabs.io/v1/speech-to-text/stream"

# Max audio to queue for a single send call (~500ms chunks work best)
WS_CHUNK_SAMPLES = 16000 // 2   # 500ms @ 16kHz


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_probability: float
    start_time: float
    end_time: float
    segments: list
    is_partial: bool = False


class ElevenLabsTranscriber:
    """
    ElevenLabs STT wrapper with a PERSISTENT WebSocket per speech segment.

    Usage in streaming:
      1. Call open_stream(source_lang)  on SPEECH_START
      2. Call send_audio(chunk)         on every incoming audio chunk
      3. Iterate aiter_results()        to get partial + final transcripts
      4. Call close_stream()            on SPEECH_END (VAD silence detected)

    REST path:
      atranscribe_segment() — HTTP API for full file upload
    """

    def __init__(
        self,
        api_key: str,
        model_id: str = "scribe_v2",
        realtime_model_id: str = "scribe_v2",   # stream endpoint uses scribe_v2 too
        language_code: str = "en",
    ):
        self.api_key = api_key
        self.model_id = model_id
        self.realtime_model_id = realtime_model_id
        self.language_code = language_code

        self._ws: Optional[websockets.WebSocketClientProtocol] = None
        self._loaded = False
        self._audio_queue: asyncio.Queue = asyncio.Queue()
        self._result_queue: asyncio.Queue = asyncio.Queue()
        self._send_task: Optional[asyncio.Task] = None
        self._recv_task: Optional[asyncio.Task] = None
        self._stream_open = False
        self._stream_lang: str = "en"

        # Compatibility attributes
        self.model_size = f"elevenlabs/{model_id}"
        self.device = "api"
        self.compute_type = "cloud"

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        if not self.api_key:
            raise ValueError("ELEVENLABS_API_KEY not set. Add it to your .env file.")
        self._loaded = True
        logger.info(f"ElevenLabs STT ready. model={self.model_id}")

    def is_loaded(self) -> bool:
        return self._loaded

    # ── Persistent stream management ─────────────────────────────────────────

    async def open_stream(self, source_language: Optional[str] = None) -> None:
        """
        Open the ElevenLabs Realtime WS. Call this on SPEECH_START.
        If a stream is already open, this is a no-op.
        """
        if self._stream_open:
            return

        lang = source_language or self.language_code
        self._stream_lang = lang
        url = (
            f"{ELEVENLABS_STT_STREAM_URL}"
            f"?model_id={self.realtime_model_id}"
            f"&language_code={lang}"
        )
        headers = {"xi-api-key": self.api_key}

        try:
            self._ws = await websockets.connect(
                url,
                additional_headers=headers,
                ping_interval=20,
                ping_timeout=30,
                open_timeout=10,
            )
            self._stream_open = True
            self._audio_queue = asyncio.Queue()
            self._result_queue = asyncio.Queue()

            # Start background tasks for sending + receiving
            self._send_task = asyncio.create_task(self._sender_loop())
            self._recv_task = asyncio.create_task(self._receiver_loop())

            logger.info(f"[ElevenLabs WS] Stream opened. lang={lang}")

        except Exception as e:
            self._stream_open = False
            self._ws = None
            logger.error(f"[ElevenLabs WS] Failed to open stream: {e}", exc_info=True)
            raise

    async def send_audio(self, audio: np.ndarray) -> None:
        """
        Queue audio chunks for sending to ElevenLabs.
        Chunks are sent in the background by _sender_loop.
        Only call when stream is open.
        """
        if not self._stream_open or audio is None or len(audio) == 0:
            return
        # Split into 500ms chunks to avoid sending too much at once
        for i in range(0, max(len(audio), 1), WS_CHUNK_SAMPLES):
            chunk = audio[i: i + WS_CHUNK_SAMPLES]
            await self._audio_queue.put(chunk)

    async def close_stream(self) -> None:
        """
        Flush remaining audio and close the ElevenLabs WS.
        Call this on SPEECH_END (VAD silence timeout).
        This stops ElevenLabs billing for this session.
        """
        if not self._stream_open:
            return

        logger.info("[ElevenLabs WS] Closing stream (silence detected)")

        # Signal sender to flush and stop
        await self._audio_queue.put(None)   # sentinel → sender will send EOF

        # Wait for sender to finish (with timeout)
        if self._send_task and not self._send_task.done():
            try:
                await asyncio.wait_for(self._send_task, timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                self._send_task.cancel()

        # Wait for receiver to finish
        if self._recv_task and not self._recv_task.done():
            try:
                await asyncio.wait_for(self._recv_task, timeout=5.0)
            except (asyncio.TimeoutError, Exception):
                self._recv_task.cancel()

        # Close the WS
        if self._ws:
            try:
                await self._ws.close()
            except Exception:
                pass
            self._ws = None

        self._stream_open = False
        # Signal result consumers that the stream is done
        await self._result_queue.put(None)
        logger.info("[ElevenLabs WS] Stream closed.")

    async def close(self) -> None:
        """Alias for close_stream — called from websocket.py on session end."""
        await self.close_stream()

    @property
    def is_stream_open(self) -> bool:
        return self._stream_open

    # ── Result iteration ──────────────────────────────────────────────────────

    async def aiter_results(self) -> AsyncGenerator[TranscriptionResult, None]:
        """
        Async generator that yields TranscriptionResult as they arrive from ElevenLabs.
        Yields both partial (is_partial=True) and final (is_partial=False) results.
        Stops when stream is closed (None sentinel from result queue).

        Usage:
            async for result in transcriber.aiter_results():
                if result.is_partial:
                    send_partial_to_client(result)
                else:
                    send_final_to_client(result)
        """
        while True:
            try:
                item = await asyncio.wait_for(self._result_queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                logger.warning("[ElevenLabs WS] Result queue timeout — stream stalled?")
                break

            if item is None:   # sentinel = stream closed
                break
            yield item

    # ── Background tasks ──────────────────────────────────────────────────────

    async def _sender_loop(self) -> None:
        """
        Background task: drain _audio_queue and send to ElevenLabs WS.
        Stops when it sees None sentinel (close_stream called).
        """
        try:
            while True:
                chunk = await self._audio_queue.get()

                if chunk is None:
                    # Send empty audio to signal end of input (flush/EOF)
                    if self._ws and self._stream_open:
                        try:
                            await self._ws.send(json.dumps({
                                "type": "audio_event",
                                "audio_base64": "",
                            }))
                        except Exception as e:
                            logger.debug(f"[ElevenLabs WS] EOF send error: {e}")
                    break

                if not self._ws or not self._stream_open:
                    break

                try:
                    await self._ws.send(json.dumps({
                        "type": "audio_event",
                        "audio_base64": self._to_pcm_b64(chunk),
                    }))
                except ConnectionClosed:
                    logger.warning("[ElevenLabs WS] Connection closed while sending")
                    break
                except Exception as e:
                    logger.error(f"[ElevenLabs WS] Send error: {e}")
                    break

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[ElevenLabs WS] Sender loop error: {e}", exc_info=True)

    async def _receiver_loop(self) -> None:
        """
        Background task: read messages from ElevenLabs WS and put into result queue.
        Stops on connection close or session_ended.
        """
        try:
            async for raw in self._ws:
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                msg_type = data.get("type", "")

                if msg_type == "interim_result":
                    # Partial transcript — show as live updating text
                    transcript_data = data.get("transcript", {})
                    text = transcript_data.get("text", "").strip()
                    lang = data.get("language_code", self._stream_lang)
                    from app.utils.lang_map import normalize_lang
                    lang = normalize_lang(lang)
                    if text:
                        await self._result_queue.put(TranscriptionResult(
                            text=text,
                            language=lang,
                            language_probability=1.0,
                            start_time=0.0,
                            end_time=0.0,
                            segments=[],
                            is_partial=True,
                        ))

                elif msg_type == "final_result":
                    # Committed final transcript
                    transcript_data = data.get("transcript", {})
                    text = transcript_data.get("text", "").strip()
                    lang = data.get("language_code", self._stream_lang)
                    from app.utils.lang_map import normalize_lang
                    lang = normalize_lang(lang)
                    if text:
                        await self._result_queue.put(TranscriptionResult(
                            text=text,
                            language=lang,
                            language_probability=1.0,
                            start_time=0.0,
                            end_time=0.0,
                            segments=[],
                            is_partial=False,
                        ))

                elif msg_type == "session_ended":
                    logger.info("[ElevenLabs WS] session_ended received")
                    break

                elif msg_type == "error":
                    logger.error(f"[ElevenLabs WS] Server error: {data}")

        except ConnectionClosed:
            logger.info("[ElevenLabs WS] Connection closed by server")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"[ElevenLabs WS] Receiver loop error: {e}", exc_info=True)
        finally:
            # Signal aiter_results to stop (in case close_stream didn't put sentinel yet)
            try:
                self._result_queue.put_nowait(None)
            except asyncio.QueueFull:
                pass

    # ── REST path: full file → HTTP API ──────────────────────────────────────

    async def atranscribe_segment(
        self,
        audio: np.ndarray,
        source_language: Optional[str] = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        """
        Transcribe a complete audio segment via ElevenLabs HTTP API.
        Used by REST endpoints (/transcribe, /pipeline).
        """
        if len(audio) == 0:
            return TranscriptionResult("", "en", 0.0, 0.0, 0.0, [], False)

        duration = len(audio) / 16000
        pcm_bytes = (audio * 32768).clip(-32768, 32767).astype("int16").tobytes()

        logger.info(f"[HTTP STT] Sending {duration:.2f}s audio to ElevenLabs HTTP API")

        form_data = {
            "model_id": self.model_id,
            "file_format": "pcm_s16le_16",
            "tag_audio_events": "false",
        }
        if source_language:
            form_data["language_code"] = source_language

        try:
            async with httpx.AsyncClient(timeout=60.0) as client:
                response = await client.post(
                    ELEVENLABS_STT_HTTP_URL,
                    headers={"xi-api-key": self.api_key},
                    data=form_data,
                    files={"file": ("audio.pcm", pcm_bytes, "application/octet-stream")},
                )

            if response.status_code != 200:
                logger.error(
                    f"[HTTP STT] ElevenLabs error {response.status_code}: {response.text}"
                )
                return TranscriptionResult("", source_language or "en", 0.0, 0.0, duration, [], False)

            data = response.json()
            text = data.get("text", "").strip()
            detected_lang = data.get("language_code") or source_language or "en"
            from app.utils.lang_map import normalize_lang
            detected_lang = normalize_lang(detected_lang)

        except Exception as e:
            logger.error(f"[HTTP STT] Request failed: {e}", exc_info=True)
            return TranscriptionResult("", source_language or "en", 0.0, 0.0, duration, [], False)

        return TranscriptionResult(
            text=text,
            language=detected_lang,
            language_probability=1.0,
            start_time=0.0,
            end_time=duration,
            segments=[],
            is_partial=False,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _to_pcm_b64(audio: np.ndarray) -> str:
        """Convert float32 numpy array to PCM s16le base64 string."""
        pcm = (audio * 32768).clip(-32768, 32767).astype("int16").tobytes()
        return base64.b64encode(pcm).decode()

    @property
    def model_info(self) -> dict:
        return {
            "model_size": self.model_size,
            "device": self.device,
            "compute_type": self.compute_type,
        }


# Backward compatibility alias
WhisperTranscriber = ElevenLabsTranscriber