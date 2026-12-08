# stt_server.py

"""
pip install --upgrade pip 
pip install transformers accelerate python-socketio uvicorn silero-vad
"""

import asyncio
import gc
import hmac
import math
import os
import sys
import threading
import socketio
import uvicorn
import torch
import numpy as np
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
import silero_vad
# silero_vad's model.py calls torch.set_num_threads(1) when it is imported: process-wide, so Whisper on the CPU (a
# machine without CUDA: the laptop) decoded on one core of 8 - a 10 s clip took 23 s with its language given, 45 s
# detected, against 7-8 s on all cores (measured 2026-12-03, Cortex register #784). So PyTorch's Whisper on a CPU gets
# every core back (initialize), or STT_TORCH_THREADS says how many. Only then: with every core, Silero VAD itself is
# 8 times slower - 1.4-2.2 s for a 44 s clip on 20 threads against 0.2 s on one (measured 2026-12-08, Cortex register
# #823) - and the live path runs it on the event loop every 0.15 s: a live session's connection was lost after 10 s.
# With Whisper on the card, on OpenVINO, or Nano, PyTorch runs nothing but Silero, which keeps its one thread.
if os.environ.get("STT_TORCH_THREADS"):
    torch.set_num_threads(int(os.environ["STT_TORCH_THREADS"]))
from concurrent.futures import ThreadPoolExecutor
import time
import zlib
from collections import deque
from typing import Optional, Callable, Dict, Any
import logging
import json
from pathlib import Path


# ---------------------------------------------------------------------------
# Whisper hallucination defenses. Empirically validated against captured
# failures (see project memory / data/probes/stt_real_audio_probe.py):
#   - whisper-large-v3-turbo confidently emits "Thank you." / "Mm-hmm." on
#     silence and on bass-heavy mouth noise.
#   - P(<|nospeech|>) at the first decoder step is 0.0 for both cases —
#     the model is not trained to flag these via the nospeech token.
#   - Avg logprob is well above any usable threshold because once the
#     model emits " Thank", subsequent tokens "you", "." follow at ~99%
#     probability ("autoregressive lock-in").
# Three layered defenses each catch a different signature:
# ---------------------------------------------------------------------------

# Layer 1 — pre-Whisper RMS gate. A clip below this energy level cannot
# plausibly contain intelligible speech (typical conversational speech is
# -20 to -25 dBFS RMS; soft whisper into a mic is -35 to -40 dBFS).
# Catches the silence false-positives that escape Silero (e.g., the
# 20260504_033626 file: -63.9 dBFS RMS, transcribed as "Thank you").
MIN_AUDIO_RMS_DBFS = -45.0

# Layer 2 — post-Whisper first-content-token probability gate. The
# autoregressive lock-in inflates avg_logprob, but the FIRST content
# token's probability accurately reflects the decoder's confidence in
# what the audio actually says. On the captured failures: first-token
# P("Thank") = 0.10 (mouth noise) and 0.29 (silence) — both well below
# 0.6. On real speech the first content token is typically > 0.5.
# Combined with the duration cap below to avoid clipping legitimate
# short utterances where a real word has many plausible competitors.
FIRST_TOKEN_PROB_THRESHOLD = 0.3
# Was 1.5s. Lowered 2026-05-05 to stop swallowing brief intentional words
# like "yes", "okay", "continue", "stop". Whisper's silence/mouth-noise
# hallucinations are typically <1s anyway (the captured failures clustered
# around 0.4-0.8s), so the filter still catches them at 1.0s while letting
# real short replies through.
SHORT_AUDIO_DURATION_S = 1.0

# Layer 3 — post-Whisper canonical hallucination blocklist. When the
# model hallucinates on a short clip, the output is heavily concentrated
# on a small set of training-data sign-offs (YouTube end-of-video
# captions are the dominant source). Match is normalised: case + non-
# alphanumerics stripped, so "Thank you.", "thank you!", " Thank you "
# all collapse to "thankyou". Only triggers on clips < SHORT_AUDIO_DURATION_S
# so a real "Thank you" mid-conversation isn't dropped.
#
# Multi-language entries cover the canonical non-English Whisper
# hallucinations on silence — added when we un-pinned `language` from 'en'
# to support multilingual STT. Korean broadcast sign-offs and
# language-specific "thanks for watching" / "subscribe" patterns are the
# most reported. CJK characters survive the normalize-to-alphanum pass
# (Python's str.isalnum() accepts them), so the entries below match
# Whisper's typical normalisation output.
HALLUCINATION_BLOCKLIST = {
    # English (most common)
    "thankyou",
    "thanksforwatching",
    "thanksforwatchingthevideo",
    "thanksforlistening",
    "thanks",
    "you",
    "mmhmm",
    "uhhuh",
    "bye",
    "byebye",
    "goodbye",
    "subscribe",
    "subscribetothechannel",
    "subscribetomychannel",
    "amaraorg",
    "amarasubtitles",
    "transcriptionbyamaraorg",
    # Korean — the most-reported non-English Whisper hallucination on
    # silence (broadcast news sign-off pattern from training data).
    "mbc뉴스김성현입니다",
    "kbs뉴스",
    "ytn뉴스",
    "시청해주셔서감사합니다",  # "thanks for watching" sign-off
    "구독과좋아요부탁드립니다",  # "subscribe and like" sign-off
    # Japanese (similar end-of-video captions)
    "ご視聴ありがとうございました",   # "thank you for watching"
    "チャンネル登録お願いします",   # "please subscribe"
    # Spanish
    "graciasporver",
    "graciasporverelvideo",
    "suscribete",
    "suscríbete",
    # Brazilian Portuguese
    "obrigadoporassistir",
    "inscrevase",
    "inscreva",
    # French
    "mercidavoirregardé",
    "mercidavoirregarde",
    "abonnezvous",
    # Italian
    "grazieperlavisione",
    "iscriviti",
}


def _normalize_for_blocklist(s: str) -> str:
    """Lowercase + strip non-alphanumerics for blocklist comparison."""
    return "".join(c.lower() for c in s if c.isalnum())


# Maximum unprocessed audio retained in a client's rolling buffer.
# History:
#   Original:  10s rolling rebase (truncated >10s utterances at the front).
#   2026-05-05: bumped to 60s to fix the truncation. That introduced a
#               *VAD compute regression*: Silero VAD on a 60s buffer takes
#               ~500-800ms on CPU, which exceeds processing_interval (0.3s).
#               Once a long utterance accumulates, VAD runs back-to-back
#               on the full buffer, never idle, CPU pegs at ~100%, and
#               segment emissions stall by 15-20s.
#   2026-05-06: lowered to 30s — matches Whisper-large-v3-turbo's native
#               encoder cap (segments longer than 30s would be truncated
#               by the processor anyway, so the 30→60 headroom was
#               always wasted). Silero VAD on 30s runs in ~250-400ms,
#               comfortably bounded under processing_interval most of
#               the time. Full > 30s support requires chunked Whisper
#               decoding (backlog STT-1).
MAX_BUFFER_SECONDS = 30

# `transcribe` (whole clips, e.g. Cortex's diarized speaker turns). Measured on
# meeting audio: Whisper decoding each turn with the language fixed made 5-16
# errors per 5 min where the streaming recogniser made 30-37; the same audio
# given whole looped ("não, não, ..." x219). These guards are Whisper's own
# (temperature fallback on a compression ratio above 2.4) plus a speech-rate cap.
CLIP_PIECE_SECONDS = 28.0
CLIP_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
CLIP_MAX_COMPRESSION = 2.4
CLIP_MAX_WORDS_PER_SECOND = 6.0
# Live segments of a sender that passes `language` in audio_data (opt-in; Cortex): decoded as clips
# (language fixed, the checks above) after raising quiet speech. Measured 2026-09-29 on phone and room
# recordings arriving at -42 to -60 dBFS: the live path's RMS gate dropped them as silence (a sonnet read
# into a phone: every segment), while the clip decoder with the language fixed and the audio raised
# transcribed the same readings with 2 errors in 99 words. One gain per segment: its RMS to
# LIVE_TARGET_DBFS, never lowered, capped so the loudest sample stays below LIVE_PEAK_DBFS and by
# LIVE_MAX_GAIN_DB; a segment below LIVE_MIN_RMS_DBFS is still silence.
LIVE_TARGET_DBFS = -20.0
LIVE_PEAK_DBFS = -1.0
LIVE_MAX_GAIN_DB = 40.0
LIVE_MIN_RMS_DBFS = -65.0
# ...and raised BEFORE the VAD decides where speech is: on audio arriving at -60 dBFS (a TV across a room)
# Silero found 15 s of 76 s of speech; raised first, all of it (measured 2026-09-30). The gain follows the
# stream: its 90th-percentile packet level over the last LIVE_LEVEL_WINDOW packets brought to
# LIVE_TARGET_DBFS (never lowered, at most LIVE_MAX_GAIN_DB), with a soft limiter against clipping.
LIVE_LEVEL_WINDOW = 300          # packets (~30 s of 100 ms packets)
# the gain is also capped by the loudest peak of the last LIVE_PEAK_WINDOW packets (the current one among
# them): at the start the level window holds only silence, and the first words, raised as much as that
# silence, were flattened by the limiter ("Como" lost). Over the whole level window, one click at -22 dBFS
# held a TV's speech (-60 dBFS) to +20 dB, too quiet for the VAD (76 s of speech -> 38 s found).
LIVE_PEAK_WINDOW = 10            # packets (~1 s)
# the pause that ends a segment for opt-in senders (they may choose it: `pause` in audio_data)
LIVE_PAUSE_RANGE = (0.3, 5.0)
# opt-in: speech shorter than this is not a segment. Raised background noise made 0.3-0.7 s segments that
# Whisper turned into "Obrigado.", "Nossa.", "Seus amigos." (a meeting room, measured 2026-09-30)
LIVE_MIN_SPEECH_SEC = 1.0
# opt-in: a segment forced out at the buffer cap is cut at the quietest LIVE_CUT_QUIET_SEC of its last
# LIVE_CUT_SEARCH_SEC (the rest stays in the buffer for the next one)
LIVE_CUT_QUIET_SEC = 0.3
LIVE_CUT_SEARCH_SEC = 4.0

# seconds kept around the speech Silero VAD finds when a clip is cut to it (OpenVINO engine; _speech_only)
CLIP_SPEECH_PAD = 0.3

# `transcribe`'s optional prompt (e.g. a vocabulary of names): Whisper was trained with at
# most 224 prompt tokens, and prompt + transcript share the decoder's 448 positions.
CLIP_MAX_PROMPT_TOKENS = 200


class STTServer:
    """
    Real-time speech-to-text server using Whisper and Silero VAD with Socket.IO.
    
    Usage:
        server = STTServer(
            model_path="models/whisper-large-v3-turbo",
            on_transcription=my_callback_function
        )
        await server.start()
    """
    
    def __init__(
        self,
        model_path: str = "models/whisper-large-v3-turbo",
        port: int = 2700,
        host: str = "0.0.0.0",
        on_transcription: Optional[Callable[[str, str, float], None]] = None,
        silence_duration: float = 0.8,
        min_speech_duration: float = 0.5,
        vad_threshold: float = 0.5,
        processing_interval: float = 0.3,
        max_workers: int = 2,
        sample_rate: int = 16000,
        enable_logging: bool = True
    ):
        """
        Initialize the Whisper server.
        
        Args:
            model_path: Path to Whisper model
            port: Server port
            host: Server host
            on_transcription: Callback function(text, client_id, duration) called when text is transcribed
            silence_duration: Seconds of silence before processing speech
            min_speech_duration: Minimum speech length to process
            vad_threshold: Voice activity detection sensitivity (0-1)
            processing_interval: How often to check for segments
            max_workers: Thread pool size for transcription
            sample_rate: Audio sample rate (Hz)
            enable_logging: Enable debug logging
        """
        self.model_path = model_path
        self.port = port
        self.host = host
        self.on_transcription = on_transcription
        self.silence_duration = silence_duration
        self.min_speech_duration = min_speech_duration
        self.vad_threshold = vad_threshold
        self.processing_interval = processing_interval
        self.max_workers = max_workers
        self.sample_rate = sample_rate
        self.enable_logging = enable_logging
        
        # Initialize components
        # The model and where it runs (README "Model and device"): STT_MODEL nano | whisper (unset: whisper) and
        # STT_DEVICE gpu | cpu (unset: the GPU when the engine has one). Cortex's Settings change both while it runs
        # (/admin/engine). What was asked but cannot be served here (no transcribe.cpp in the image, no model file, no
        # card) falls back to Whisper, said in the log - never no engine.
        self.want_model = (os.environ.get("STT_MODEL") or "whisper").strip().lower()
        self.want_device = (os.environ.get("STT_DEVICE") or "").strip().lower()
        self.model_name = "whisper"            # what serves, once initialize() has loaded it
        on_cuda = torch.cuda.is_available() and self.want_device != "cpu"
        self.device = "cuda" if on_cuda else "cpu"
        self.torch_dtype = torch.float16 if on_cuda else torch.float32
        self.whisper_model = None
        self.processor = None
        # Whisper's engine (ov_whisper.py): "torch" (default - PyTorch, on CUDA when there is one) or "openvino" (an
        # Intel GPU or a CPU-only machine; STT_OV_DEVICE GPU|CPU, STT_OV_MODEL the converted model). OpenVINO asked but
        # not there (the default image has no OpenVINO, the model is missing): PyTorch, said in the log.
        self.engine = (os.environ.get("STT_ENGINE") or "torch").strip().lower()
        # the engine that is not PyTorch's Whisper, when one serves: OpenVINO's Whisper (ov_whisper.py) or Nano on
        # transcribe.cpp (nano_cpp.py) - the same contract, decode(pcm, language, temperature, prompt, words, allowed)
        self.ext = None
        self._choices = None                   # choices(): what this image can serve here
        self.vad_model = None
        self.clip_vad_model = None
        self.vad_onnx = False               # Silero on the ONNX runtime: PyTorch's Whisper on a CPU only (initialize)
        self.thread_pool = None
        # One decode on the GPU at a time. The worker threads share one compiled Whisper (torch.compile
        # "reduce-overhead": CUDA graphs), which is not safe to run from two threads at once: overlapping
        # requests hung every worker on the GPU for good (measured 2026-10-06: four clients at once hung it
        # within seconds, the same sixteen requests one after another never did). Held per live segment and
        # per piece of a clip (seconds), so a live stream waits at most for one piece of someone's recording.
        self.gpu_lock = threading.Lock()
        # The GPU on request (README "Releasing the GPU"): another application (Cortex, ingesting documents) may ask
        # for the card's memory back. Released, Whisper waits in host memory (measured 2026-10-16: frees ~1.8 GB of
        # the card, back in 0.25 s, the same text); a request that arrives meanwhile brings it back first and is
        # served - slower by that, never refused. A release is a lease: when it lapses the model comes back by itself,
        # so a caller that died cannot leave it away.
        self.model_state = "loaded"            # loaded | released
        self.lease = {"until": None, "reason": "", "by": ""}
        # Started by a lease's release (the process re-executed itself, _reexec): Whisper loads in host memory and the
        # GPU is not touched - a live CUDA context alone holds ~440 MiB of the card (measured 2026-11-17, Cortex
        # register #468), which moving the model to the host could not give back. A request, /admin/load or the
        # lapse brings it to the GPU (_to_gpu).
        until = float(os.environ.pop("STT_LEASE_UNTIL", "0") or 0)
        self.start_released = until > time.time() and self.device == "cuda"     # Nano on the card too (_load_nano)
        if self.start_released:
            self.model_state = "released"
            self.lease = {"until": until, "reason": os.environ.pop("STT_LEASE_REASON", ""), "by": os.environ.pop("STT_LEASE_BY", "")}
        self.server = None
        self.active_transcriptions = 0
        
        # Socket.IO setup
        self.sio = socketio.AsyncServer(
            cors_allowed_origins="*",
            logger=False,  # ✅ Disable Socket.IO internal logging
            engineio_logger=False,  # ✅ Disable EngineIO internal logging
            async_mode='asgi',
            # `transcribe` carries a whole speaker turn (PCM16 16 kHz = 32 KB/s); the
            # default 1 MB dropped the connection on turns over ~31 s (measured)
            max_http_buffer_size=32 * 1024 * 1024
        )
        self.app = socketio.ASGIApp(self.sio, other_asgi_app=self._admin_app)   # /admin/*: the GPU on request
        
        # Client transcriber storage, keyed by the clientId a sender chose (or client-<sid>)
        self.client_transcribers = {}
        # the clientIds each connection sent audio under: freed when it disconnects (keyed by
        # clientId, a transcriber outlived its connection - memory kept for good, and a sender
        # reconnecting under the same clientId had the old connection's leftover audio
        # transcribed into its new session; measured 2026-09-29)
        self.sid_clients: Dict[str, set] = {}
        
        # Setup Socket.IO event handlers
        self._setup_socketio_handlers()
        
        # Setup logging
        if self.enable_logging:
            logging.basicConfig(level=logging.INFO)
            self.logger = logging.getLogger(__name__)
        else:
            self.logger = logging.getLogger(__name__)
            self.logger.setLevel(logging.WARNING)

    @classmethod
    def from_config(cls, config_path: str = "stt.server.settings.json"):
        """Create server instance from configuration file."""
        config_file = Path(config_path)
        
        if not config_file.exists():
            print(f"⚠️ Config file {config_path} not found, using defaults")
            return cls()
        
        with open(config_file, 'r') as f:
            config = json.load(f)
        
        return cls(**config)
    
    def _setup_socketio_handlers(self):
        """Setup Socket.IO event handlers."""
        
        @self.sio.event
        async def connect(sid, environ):
            """Handle client connection."""
            client_info = f"client-{sid[:8]}"
            # ✅ ESSENTIAL: Session status change
            if self.enable_logging:
                print(f"🔗 Session STARTED: {client_info}")
            
            # Create transcriber for this client
            self.client_transcribers[sid] = self._ClientTranscriber(self)
            
            # Send connection confirmation
            await self.sio.emit('connection_status', {'status': 'connected'}, room=sid)
        
        @self.sio.event
        async def disconnect(sid):
            """Handle client disconnection."""
            client_info = f"client-{sid[:8]}"
            # ✅ ESSENTIAL: Session status change
            if self.enable_logging:
                print(f"❌ Session ENDED: {client_info}")
            
            # Clean up its transcribers: the one made on connect, and those of the clientIds it
            # sent audio under, unless another connection still sends under the same clientId
            self.client_transcribers.pop(sid, None)
            for client_id in self.sid_clients.pop(sid, set()):
                if not any(client_id in ids for ids in self.sid_clients.values()):
                    self.client_transcribers.pop(client_id, None)

        @self.sio.event
        async def client_disconnected(sid, data):
            """Handle notification from LLM Assistant that a client disconnected."""
            client_id = data.get('clientId')
            # ✅ ESSENTIAL: Session cleanup status
            if self.enable_logging:
                print(f"🧹 Session CLEANUP requested: {client_id}")
            
            # Find and clean up any transcriber sessions for this client
            # Since we store transcribers by Socket.IO session ID (sid), we need to
            # check if any transcriber corresponds to this client_id
            transcribers_to_remove = []
            
            for session_id, transcriber in self.client_transcribers.items():
                # The client_id from LLM Assistant corresponds to the original client
                # We might need to clean up based on the client_id pattern
                if session_id == client_id or f"client-{session_id[:8]}" == client_id:
                    transcribers_to_remove.append(session_id)
            
            # Clean up identified transcribers
            for session_id in transcribers_to_remove:
                if session_id in self.client_transcribers:
                    # ✅ ESSENTIAL: Cleanup confirmation
                    if self.enable_logging:
                        print(f"🧹 Session CLEANED: {session_id}")
                    del self.client_transcribers[session_id]
            
            # if self.enable_logging:
            #     print(f"🧹 Cleanup completed for client: {client_id}")                

        @self.sio.event
        async def cleanup_client(sid, data):
            """Handle cleanup request from LLM Assistant for a specific client."""
            client_id = data.get('clientId')
            # ✅ ESSENTIAL: Session cleanup status
            if self.enable_logging:
                print(f"🧹 Session CLEANUP requested: {client_id}")
            
            # Track which sessions were cleaned up
            cleaned_sessions = []
            
            # Remove transcribers that match this client_id
            # Since the LLM Assistant sends the exact client_id, we can match directly
            sessions_to_remove = []
            for session_id in list(self.client_transcribers.keys()):
                if session_id == client_id:
                    sessions_to_remove.append(session_id)
            
            # Clean up identified sessions
            for session_id in sessions_to_remove:
                if session_id in self.client_transcribers:
                    # ✅ ESSENTIAL: Cleanup confirmation
                    if self.enable_logging:
                        print(f"🧹 Session CLEANED: {session_id}")
                    del self.client_transcribers[session_id]
                    cleaned_sessions.append(session_id)
            
            # Confirm cleanup back to LLM Assistant
            await self.sio.emit('cleanup_confirmed', {
                'clientId': client_id,
                'cleanedSessions': cleaned_sessions,
                'timestamp': time.time()
            }, room=sid)
            
            # if self.enable_logging:
            #     print(f"✅ Cleanup completed for client: {client_id}, removed {len(cleaned_sessions)} sessions")


        async def emit_segment(sid, client_id, transcriber, audio_segment, span):
            """Transcribe one segment and send it to the sender and the clientId's room. Opt-in senders
            (transcriber.clip) get the clip decoder and a transcription even when it was rejected
            (empty text, `rejected` set), so they know the span was handled."""
            transcriber.inflight += 1
            try:
                await _emit_segment(sid, client_id, transcriber, audio_segment, span)
            finally:
                transcriber.inflight -= 1

        async def _emit_segment(sid, client_id, transcriber, audio_segment, span):
            duration = len(audio_segment) / self.sample_rate
            print(f"[DIAG] segment READY client={client_id[:8]} dur={duration:.2f}s — entering transcribe", flush=True)
            _t0 = time.time()
            rejected, result = None, {}
            if transcriber.clip:
                loop = asyncio.get_event_loop()
                result = await loop.run_in_executor(self.thread_pool, self._transcribe_live_clip_sync,
                                                    audio_segment.astype(np.float32), transcriber.language)
                text, rejected = (result.get("text") or "").strip(), result.get("rejected")
            else:
                text = await self._transcribe_async(audio_segment, client_id)
            print(f"[DIAG] transcribe DONE client={client_id[:8]} wall={time.time() - _t0:.2f}s text={text!r}", flush=True)
            if not transcriber.clip and not (text and len(text.strip()) > 1):
                return
            if text and self.enable_logging:
                print(f"🗣️ [{duration:.1f}s] {client_id}: {text}")
            payload = {"text": text, "duration": duration, "client_id": client_id, "ts": time.time(),
                       # the segment's place in the sender's stream, in seconds from its first audio
                       "start": round(span[0], 3), "end": round(span[1], 3)}
            if transcriber.clip:
                payload["rejected"] = rejected
                # each word [text, start, end] in stream seconds (Cortex gives each word its speaker)
                payload["words"] = [[w, round(span[0] + a, 3), round(span[0] + b, 3)]
                                    for seg in (result.get("segments") or []) for w, a, b in seg["words"]]
            # to everyone subscribed to this clientId (e.g., agent_server), the sender among them
            await self.sio.emit("transcription", payload, room=client_id)
            # LEGACY: also to the sender's own socket (so a legacy sender gets each one twice; kept
            # for the apps written against it). Opt-in senders get it once.
            if not transcriber.clip:
                await self.sio.emit("transcription", payload, room=sid)
            if text and self.on_transcription:
                try:
                    self.on_transcription(text, client_id, duration)
                except Exception as e:
                    self.logger.error(f"Error in transcription callback: {e}")

        @self.sio.event
        async def audio_data(sid, data):
            """Handle incoming audio data: {audioData: PCM16 16 kHz mono bytes, clientId, language?}
            (or raw bytes, legacy). `language` present (a Whisper code such as "pt", or null to
            detect) opts the clientId into the clip decoder (_transcribe_live_clip_sync)."""
            try:
                # Handle new format with client ID
                if isinstance(data, dict) and 'audioData' in data and 'clientId' in data:
                    audio_data = data['audioData']
                    client_id = data['clientId']
                else:
                    # Legacy format (raw audio data)
                    audio_data = data
                    client_id = f"client-{sid[:8]}"

                # Ensure the sender is in the client_id room (idempotent)
                await self.sio.enter_room(sid, client_id)
                self.sid_clients.setdefault(sid, set()).add(client_id)

                # CREATE OR GET TRANSCRIBER USING THE CLIENT_ID (not sid)
                if client_id not in self.client_transcribers:
                    if self.enable_logging:
                        print(f"🆕 Session CREATED: {client_id}")
                    self.client_transcribers[client_id] = self._ClientTranscriber(self)
                transcriber = self.client_transcribers[client_id]
                if isinstance(data, dict) and "language" in data:
                    transcriber.clip, transcriber.language = True, data.get("language") or None
                    transcriber.min_speech = LIVE_MIN_SPEECH_SEC
                    if data.get("pause") is not None:
                        transcriber.pause = float(np.clip(float(data["pause"]), *LIVE_PAUSE_RANGE))

                # Convert binary PCM16 -> float32 (-1..1)
                if isinstance(audio_data, (bytes, bytearray)):
                    samples = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
                else:
                    return  # unsupported format (keep silent to avoid log spam)

                if transcriber.clip:
                    samples = transcriber.raise_level(samples)
                transcriber.add_audio(samples.tolist())

                # [DIAG] Audio flow: log every ~50 packets (~5s at 100ms packets) so
                # we can see audio is reaching us. Tracks buffer growth too.
                if not hasattr(transcriber, "_pkt_count"):
                    transcriber._pkt_count = 0
                transcriber._pkt_count += 1
                if transcriber._pkt_count % 50 == 0:
                    print(
                        f"[DIAG] audio_data pkt#{transcriber._pkt_count} "
                        f"client={client_id[:8]} buf_len={len(transcriber.audio_buffer)} "
                        f"buf_s={len(transcriber.audio_buffer)/self.sample_rate:.1f}s "
                        f"last_processed={transcriber.last_processed_time:.2f}s",
                        flush=True,
                    )

                # Check for ready segments
                audio_segment = transcriber.get_ready_segment()
                if audio_segment is not None:
                    await emit_segment(sid, client_id, transcriber, audio_segment, transcriber.last_span)

            except Exception as e:
                self.logger.error(f"Error processing audio from {sid}: {e}")

        @self.sio.event
        async def audio_end(sid, data):
            """The sender's audio for a clientId has ended ({clientId}, with an ack): the speech still
            in its buffer is transcribed and sent now, without waiting for a pause after it. Answers
            {"segments": n} once they are all sent."""
            client_id = (data or {}).get("clientId") or f"client-{sid[:8]}"
            transcriber = self.client_transcribers.get(client_id)
            if transcriber is None:
                return {"segments": 0}
            # segments already being transcribed are sent before this answers (the sender may disconnect then)
            waited = 0.0
            while transcriber.inflight and waited < 120:
                await asyncio.sleep(0.05)
                waited += 0.05
            held = len(transcriber.audio_buffer) / self.sample_rate
            last = transcriber.last_processed_time
            pending = transcriber.remaining_segments()
            print(f"[DIAG] audio_end client={client_id[:8]} buffer={held:.1f}s last_processed={last:.2f}s "
                  f"waited={waited:.2f}s segments={[(round(a, 1), round(b, 1)) for _, (a, b) in pending]}", flush=True)
            for audio_segment, span in pending:
                await emit_segment(sid, client_id, transcriber, audio_segment, span)
            return {"segments": len(pending)}

        @self.sio.event
        async def subscribe_transcripts(sid, data):
            """Allow a socket (e.g., agent_server) to subscribe to transcripts for a clientId."""
            client_id = (data or {}).get("clientId")
            # token = (data or {}).get("token")  # optional: verify if you add auth

            if not client_id:
                return await self.sio.emit("error", {"msg": "missing clientId"}, room=sid)

            await self.sio.enter_room(sid, client_id)
            if self.enable_logging:
                print(f"👂 Subscribed {sid[:8]} to transcripts room: {client_id}")

            await self.sio.emit("subscribed", {"clientId": client_id}, room=sid)

        @self.sio.event
        async def transcribe(sid, data):
            """Transcribe one finished clip (called with an ack, e.g. `await client.call(...)`).

            data: {"audio": PCM16 16 kHz mono bytes, "language": Whisper code such as "pt"
            or None (detect), "prompt": optional text Whisper takes as preceding context, e.g.
            a vocabulary of names}. Answers {"text": str, "rejected": reason or None}.
            Used by Cortex to re-transcribe each diarized speaker turn after its fast
            streaming draft; the live `audio_data` path above is unaffected."""
            data = data or {}
            audio = data.get("audio")
            if not isinstance(audio, (bytes, bytearray)) or len(audio) < 2:
                return {"text": "", "rejected": "no audio"}
            pcm = np.frombuffer(bytes(audio[: len(audio) - len(audio) % 2]), dtype=np.int16).astype(np.float32) / 32768.0
            language = data.get("language") or None
            prompt = (data.get("prompt") or "").strip() or None
            words = bool(data.get("words"))       # each piece's words with their times (segments)
            # no language given, a list of them: detected among those only ("languages": ["en", "pt"]) - over all of
            # Whisper's, a room's noise came back as Japanese (Cortex register #652, 2026-11-25)
            allowed = [str(c) for c in (data.get("languages") or []) if isinstance(c, str) and c] if language is None else []
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(self.thread_pool, self._transcribe_clip_sync, pcm, language, prompt, words, allowed)


    def _load_openvino(self) -> bool:
        """STT_ENGINE=openvino: the OpenVINO engine loaded (True), or why not, said (False: PyTorch serves)."""
        model = os.environ.get("STT_OV_MODEL") or "data/models/whisper-large-v3-turbo-int8-ov"
        # STT_DEVICE (the choice Cortex's Settings send) before STT_OV_DEVICE (the image's own default)
        device = {"gpu": "GPU", "cpu": "CPU"}.get(self.want_device) or os.environ.get("STT_OV_DEVICE") or "CPU"
        try:
            from ov_whisper import OvWhisper
            self.ext = OvWhisper(model, device)
            return True
        except Exception as e:  # noqa: BLE001 - no OpenVINO in the image, no model, no device: PyTorch instead
            print(f"⚠️ STT_ENGINE=openvino but the OpenVINO engine cannot load ({type(e).__name__}: {e}); "
                  f"PyTorch serves instead", flush=True)
            self.ext = None
            self.engine = "torch"
            return False

    # ── the model and the device (README "Model and device") ──────────────────────────────────────────────
    def _nano_file(self, device: str) -> str:
        """Nano's GGUF file for a device: 8-bit weights on the card, 4-bit on a CPU (nano_cpp.py, measured)."""
        folder = os.environ.get("STT_NANO_DIR") or "data/models/cohere-transcribe-2.0-nano-gguf"
        name = (os.environ.get("STT_NANO_FILE_GPU") or "cohere-transcribe-2.0-nano-Q8_0.gguf") if device == "gpu" \
            else (os.environ.get("STT_NANO_FILE_CPU") or "cohere-transcribe-2.0-nano-Q4_K_M.gguf")
        return os.path.join(folder, name)

    def _nano_why_not(self, device: str) -> Optional[str]:
        """None when Nano can serve on `device` here; else why not."""
        if not os.path.isfile(self._nano_file(device)):
            return f"no model file {self._nano_file(device)}"
        try:
            import nano_cpp
            return nano_cpp.available(device)
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"

    def _whisper_why_not(self, device: str) -> Optional[str]:
        """None when Whisper can serve on `device` here (its engine being the image's: OpenVINO or PyTorch)."""
        if self.engine == "openvino":
            try:
                import openvino as ov
                if device == "gpu" and "GPU" not in ov.Core().available_devices:
                    return "OpenVINO finds no GPU"
                return None
            except Exception as e:  # noqa: BLE001
                return f"{type(e).__name__}: {e}"
        if device == "gpu" and not torch.cuda.is_available():
            return "no NVIDIA card answers"
        return None

    def choices(self) -> dict:
        """What this image can serve on this machine: {"available": [{"model", "device"}, ...], "unavailable":
        {"nano/gpu": why, ...}} - asked once (each answer loads a library), then kept."""
        if self._choices is None:
            available, unavailable = [], {}
            for model, why_not in (("nano", self._nano_why_not), ("whisper", self._whisper_why_not)):
                for device in ("gpu", "cpu"):
                    why = why_not(device)
                    if why is None:
                        available.append({"model": model, "device": device})
                    else:
                        unavailable[f"{model}/{device}"] = why
            self._choices = {"available": available, "unavailable": unavailable}
        return self._choices

    def _load_nano(self) -> bool:
        """STT_MODEL=nano: Nano on transcribe.cpp loaded (True), or why not, said (False: Whisper serves). STT_DEVICE
        unset: the card when Nano can run there, else the CPU."""
        device = self.want_device if self.want_device in ("gpu", "cpu") else \
            ("gpu" if self._nano_why_not("gpu") is None else "cpu")
        try:
            from nano_cpp import NanoCpp
            # started again by a lease's release: nothing loaded, nothing opened on the card, until it is asked for
            away = self.start_released and device == "gpu"
            self.ext = NanoCpp(self._nano_file(device), device, int(os.environ.get("STT_THREADS") or 0), load=not away)
            self.model_name = "nano"
            if self.start_released and not away:        # on the CPU: there is nothing to keep off a card
                self.model_state, self.start_released = "loaded", False
            return True
        except Exception as e:  # noqa: BLE001 - no transcribe.cpp in the image, no file, no card: Whisper instead
            print(f"⚠️ STT_MODEL=nano on the {device} but Nano cannot load ({type(e).__name__}: {e}); "
                  f"Whisper serves instead", flush=True)
            self.ext = None
            return False

    def set_engine(self, model: str, device: str) -> dict:
        """Another model or device, asked while running (/admin/engine): the process starts again in its place with
        the choice in its environment (_reexec), so what the first engine held - the card's memory and PyTorch's
        context on it (~440 MiB, Cortex register #468) - goes with it. Not while audio is being transcribed, unless
        the caller insists (`force`): a live stream would lose what it holds."""
        model, device = str(model or "").strip().lower(), str(device or "").strip().lower()
        if {"model": model, "device": device} not in self.choices()["available"]:
            why = self.choices()["unavailable"].get(f"{model}/{device}") or "not a model and device of this service"
            return {"ok": False, "error": f"{model} on the {device}: {why}", **self.state()}
        now = self.state()
        if (now["model"], now["on"]) == (model, device):
            return {"ok": True, "restarting": False, **now}
        os.environ.update(STT_MODEL=model, STT_DEVICE=device)
        for k in ("STT_LEASE_UNTIL", "STT_LEASE_REASON", "STT_LEASE_BY"):
            os.environ.pop(k, None)
        threading.Thread(target=self._reexec, args=("another model or device",), daemon=True).start()
        print(f"🔀 engine: {now['model']} on the {now['on']} -> {model} on the {device}; the process starts again", flush=True)
        return {"ok": True, "restarting": True, **now, "next": {"model": model, "device": device}}

    def busy(self) -> bool:
        """Whether audio is being transcribed, or a live stream sent some in the last 5 seconds (its buffer keeps
        the last 30 s for as long as the sender stays connected: not a sign of work)."""
        recent = time.time() - 5
        return self.active_transcriptions > 0 or any(t.inflight or t.last_audio > recent
                                                     for t in self.client_transcribers.values())

    async def initialize(self):
        """Load models and initialize components."""
        if self.want_model == "nano" and self._load_nano():
            # Nano is transcribe.cpp's: PyTorch's Whisper is not loaded and PyTorch opens nothing on the card; Silero
            # VAD still runs on PyTorch, on the CPU
            self.vad_model = silero_vad.load_silero_vad()
            self.thread_pool = ThreadPoolExecutor(max_workers=self.max_workers)
            print("✅ Models loaded successfully (Nano on transcribe.cpp)")
            return
        if self.engine == "openvino" and self._load_openvino():
            # Whisper is OpenVINO's: PyTorch's is not loaded (3.7 GB of host memory on the CPU); Silero VAD still runs
            # on PyTorch
            self.vad_model = silero_vad.load_silero_vad()
            self.thread_pool = ThreadPoolExecutor(max_workers=self.max_workers)
            print("✅ Models loaded successfully (OpenVINO)")
            return
        print("🔄 Loading Whisper model...")
        if self.device == "cpu" and not os.environ.get("STT_TORCH_THREADS"):
            torch.set_num_threads(os.cpu_count() or 1)      # PyTorch's Whisper on a CPU: every core (see the import)
        
        # Load Whisper
        self.whisper_model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_path,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=True
        ).to("cpu" if self.start_released else self.device)
        self.whisper_model = torch.compile(self.whisper_model, mode="reduce-overhead", fullgraph=True)
        
        self.processor = AutoProcessor.from_pretrained(self.model_path)
        
        # Load Silero VAD. With PyTorch's Whisper on a CPU, PyTorch has every core (the import's note) and Silero on
        # PyTorch is then too slow for the live path - the session's socket was lost and the engine check hung
        # (measured 2026-12-08, Cortex register #823): Silero runs on the ONNX runtime there, which PyTorch's threads
        # do not touch (the same speech spans on three recordings, in half the time; the clip path too)
        self.vad_onnx = self.device == "cpu"
        self.vad_model = silero_vad.load_silero_vad(onnx=self.vad_onnx)
        
        # Create thread pool
        self.thread_pool = ThreadPoolExecutor(max_workers=self.max_workers)
        
        print("✅ Models loaded successfully")
    
    # ── the GPU on request ────────────────────────────────────────────────────────────────────────────────
    def _to_gpu(self) -> float:
        """Called with gpu_lock held: the released model back on the GPU; the seconds it took."""
        t = time.time()
        if self.ext is not None:
            self.ext.load()
        else:
            self.whisper_model.to(self.device)
        self.model_state = "loaded"
        return time.time() - t

    def _on_gpu(self) -> None:
        """Called with gpu_lock held, before a decode: a released model comes back first."""
        if self.model_state == "released":
            dt = self._to_gpu()
            print(f"🎛️ GPU: model back on the GPU for a request ({dt:.2f} s); "
                  f"lease of {self.lease['by'] or '?'} still open until it is renewed or lapses", flush=True)

    def _reexec(self, why: str = "GPU lease, without the GPU") -> None:
        """The process started again in its place (same pid, same command), the lease in its environment: it comes up
        with Whisper in host memory and no context on the card. Holds gpu_lock from the release on, so no decode starts
        meanwhile; waits a moment for the release's answer to reach the caller."""
        self.gpu_lock.acquire()
        time.sleep(0.5)
        print(f"🔁 the process starts again ({why})", flush=True)
        os.execv(sys.executable, list(getattr(sys, "orig_argv", None) or [sys.executable, *sys.argv]))

    def release_gpu(self, reason: str, minutes: float, by: str) -> dict:
        """Whisper off the card once the decode in flight ends (the lock); the lease renewed when already away. With a
        context open on the card and no live session connected, the process starts again without one (_reexec): moving
        Whisper to host memory gave back its memory but not the context's ~440 MiB (Cortex register #468). A live
        session (audio streaming) keeps the process: Whisper goes to host memory, as before."""
        minutes = max(1.0, min(120.0, float(minutes or 10)))
        if not self.gpu_lock.acquire(timeout=60):
            return {"ok": False, "error": "a decode held the GPU for over 60 s", **self.state()}
        restart = False
        if self.ext is not None:
            try:
                # Nano on the card and no live session: the process starts again, as below for PyTorch - unloading
                # gives back the model's ~500 MiB and leaves the CUDA context's ~400 (measured 2026-12-08, nano_cpp.py)
                if self.model_name == "nano" and self.ext.device == "GPU" and self.model_state == "loaded" \
                        and not self.client_transcribers:
                    self.lease = {"until": time.time() + minutes * 60, "reason": str(reason)[:100], "by": str(by)[:60]}
                    os.environ.update(STT_LEASE_UNTIL=str(self.lease["until"]), STT_LEASE_REASON=self.lease["reason"],
                                      STT_LEASE_BY=self.lease["by"])
                    self.model_state = "released"
                    threading.Thread(target=self._reexec, daemon=True).start()
                    print(f"🎛️ GPU released for {self.lease['by'] or '?'} ({self.lease['reason'] or 'no reason'}), "
                          f"{minutes:g} min: Nano and its context given back, the process starts again", flush=True)
                    return {"ok": True, "freed_mib": 0, "restarting": True, **self.state()}
                if self.ext.device != "CPU" and self.model_state == "loaded":
                    self.ext.unload()                 # the pipeline's memory, the card's included; compiled again on use
                    self.model_state = "released"
                self.lease = {"until": time.time() + minutes * 60, "reason": str(reason)[:100], "by": str(by)[:60]}
            finally:
                self.gpu_lock.release()
            print(f"🎛️ GPU released for {self.lease['by'] or '?'} ({self.lease['reason'] or 'no reason'}), {minutes:g} min "
                  f"({self.state()['engine']} on {self.ext.device}: {'unloaded' if self.model_state == 'released' else 'nothing on a GPU'})", flush=True)
            return {"ok": True, "freed_mib": 0, **self.state()}
        try:
            before = torch.cuda.memory_reserved() if self.device == "cuda" else 0
            if self.device == "cuda" and torch.cuda.is_initialized() and not self.client_transcribers:
                restart = True
                self.lease = {"until": time.time() + minutes * 60, "reason": str(reason)[:100], "by": str(by)[:60]}
                os.environ.update(STT_LEASE_UNTIL=str(self.lease["until"]), STT_LEASE_REASON=self.lease["reason"],
                                  STT_LEASE_BY=self.lease["by"])
                self.model_state = "released"
                threading.Thread(target=self._reexec, daemon=True).start()
                print(f"🎛️ GPU released for {self.lease['by'] or '?'} ({self.lease['reason'] or 'no reason'}), "
                      f"{minutes:g} min: {before // 2**20} MiB and the context given back, the process starts again", flush=True)
                return {"ok": True, "freed_mib": before // 2**20, "restarting": True, **self.state()}
            if self.model_state == "loaded" and self.device == "cuda":
                self.whisper_model.to("cpu")
                gc.collect()
                torch.cuda.empty_cache()
                self.model_state = "released"
            self.lease = {"until": time.time() + minutes * 60, "reason": str(reason)[:100], "by": str(by)[:60]}
            freed = (before - torch.cuda.memory_reserved()) // 2**20 if self.device == "cuda" else 0
        finally:
            self.gpu_lock.release()
        print(f"🎛️ GPU released for {self.lease['by'] or '?'} ({self.lease['reason'] or 'no reason'}), "
              f"{minutes:g} min, freed {freed} MiB", flush=True)
        return {"ok": True, "freed_mib": freed, **self.state()}

    def load_gpu(self, why: str = "asked") -> dict:
        with self.gpu_lock:
            was = self.model_state
            dt = self._to_gpu() if was == "released" else 0.0
            self.lease = {"until": None, "reason": "", "by": ""}
        if was == "released":
            print(f"🎛️ GPU: model back ({why}; {dt:.2f} s)", flush=True)
        return {"ok": True, **self.state()}

    def state(self) -> dict:
        until = self.lease["until"]
        engine = "torch" if self.ext is None else "transcribe.cpp" if self.model_name == "nano" else "openvino"
        on = ("gpu" if self.device == "cuda" else "cpu") if self.ext is None else self.ext.device.lower()
        return {"state": self.model_state, "device": f"{engine}:{self.ext.device}" if self.ext is not None else self.device,
                "engine": engine,
                # the model that serves and where ("gpu" | "cpu"), and what else this image can serve here (/admin/engine)
                "model": self.model_name, "on": on, "choices": self.choices(),
                # what a status page names: the model's file or folder, and the runtime with its version
                "file": self._model_file(), "runtime": self._runtime(engine),
                "lease": {**self.lease, "until": until, "seconds_left": max(0, round(until - time.time())) if until else None},
                # PyTorch's own count: 0 for the other engines, which do not report theirs
                "gpu_mib": torch.cuda.memory_reserved() // 2**20 if self.ext is None and self.device == "cuda" else 0}

    def _model_file(self) -> str:
        """The name of what is loaded: Nano's GGUF file, else the Whisper folder (PyTorch's or OpenVINO's)."""
        path = getattr(self.ext, "path", None) or getattr(self.ext, "model_dir", None) or self.model_path
        return os.path.basename(str(path).rstrip("/"))

    @staticmethod
    def _runtime(engine: str) -> dict:
        """{name, version} of what runs the model: transcribe.cpp, OpenVINO GenAI or PyTorch (with Transformers)."""
        from importlib import metadata
        name, package = {"transcribe.cpp": ("transcribe.cpp", "transcribe-cpp"),
                         "openvino": ("OpenVINO GenAI", "openvino-genai")}.get(engine, ("PyTorch", "torch"))
        try:
            version = metadata.version(package)
        except Exception:  # noqa: BLE001 - a detail of the state
            version = ""
        return {"name": name, "version": version}

    async def _lease_watch(self) -> None:
        """A lapsed lease brings the model back (a caller that died never leaves it away)."""
        while True:
            await asyncio.sleep(10)
            until = self.lease["until"]
            if until and time.time() > until:
                await asyncio.get_event_loop().run_in_executor(None, self.load_gpu, "the lease lapsed")

    async def _admin_app(self, scope, receive, send) -> None:
        """POST /admin/release {reason, minutes, by} · POST /admin/load · GET /admin/state · POST /admin/engine {model,
        device, force?}. Only with the header X-Admin-Secret = SPEECH_ADMIN_SECRET (the service's .env); unset, there
        are no admin routes."""
        if scope["type"] == "lifespan":               # socket.io hands the lifespan to this app
            while True:
                msg = await receive()
                if msg["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif msg["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return

        async def answer(status: int, body: dict) -> None:
            data = json.dumps(body).encode()
            await send({"type": "http.response.start", "status": status,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())]})
            await send({"type": "http.response.body", "body": data})

        secret = os.environ.get("SPEECH_ADMIN_SECRET", "")
        path, method = scope.get("path", ""), scope.get("method", "")
        if not secret or not path.startswith("/admin/"):
            return await answer(404, {"detail": "not found"})
        given = dict(scope.get("headers") or []).get(b"x-admin-secret", b"").decode("latin-1")
        if not hmac.compare_digest(given, secret):
            return await answer(403, {"detail": "wrong or missing X-Admin-Secret"})
        raw = b""
        while True:
            msg = await receive()
            raw += msg.get("body", b"")
            if not msg.get("more_body"):
                break
        try:
            body = json.loads(raw) if raw else {}
        except ValueError:
            return await answer(400, {"detail": "the body is not JSON"})
        loop = asyncio.get_event_loop()
        if path == "/admin/state" and method == "GET":
            return await answer(200, self.state())
        if path == "/admin/release" and method == "POST":
            return await answer(200, await loop.run_in_executor(
                None, self.release_gpu, body.get("reason", ""), body.get("minutes", 10), body.get("by", "")))
        if path == "/admin/load" and method == "POST":
            return await answer(200, await loop.run_in_executor(None, self.load_gpu, "asked"))
        if path == "/admin/engine" and method == "POST":
            if self.busy() and not body.get("force"):
                return await answer(409, {"ok": False, "busy": True, "error": "audio is being transcribed", **self.state()})
            out = await loop.run_in_executor(None, self.set_engine, body.get("model"), body.get("device"))
            return await answer(200 if out.get("ok") else 400, out)
        return await answer(404, {"detail": "not found"})

    def _log_thread_usage(self, action: str, client_info: str = ""):
        """Log thread pool usage changes."""
        if action == "start":
            self.active_transcriptions += 1
            # if self.enable_logging:
            #     print(f"🧵 Thread ACQUIRED {client_info} | Active: {self.active_transcriptions}/{self.max_workers}")
        elif action == "end":
            self.active_transcriptions -= 1
            # if self.enable_logging:
            #     print(f"🧵 Thread RELEASED {client_info} | Active: {self.active_transcriptions}/{self.max_workers}")
    

    def _transcribe_sync(self, audio_segment: np.ndarray, client_id: str) -> str:
        """Synchronous transcription function.

        Three-layer defense against the well-documented whisper-large-v3-turbo
        hallucination class ("Thank you." / "Mm-hmm." on silence and on
        bass-heavy mouth noise). See module-level constants and project
        memory for the empirical justification.

          1. Pre-Whisper RMS gate (MIN_AUDIO_RMS_DBFS): drop any segment
             whose energy is below the no-speech-possible floor.
          2. Whisper generate() with auto-language-detect (language=None)
             so Portuguese/Spanish/French/Italian/Japanese/etc. speech is
             transcribed in the source language. We previously pinned
             language='en' to suppress non-English hallucinations on
             silence (e.g., the Korean "MBC 뉴스 김성현입니다."), but the
             RMS gate (1) and first-token-probability gate (3b) are
             language-agnostic and catch those degenerate inputs at the
             source. Multi-language entries in HALLUCINATION_BLOCKLIST
             cover the canonical sign-off hallucinations across the
             languages we support.
          3. Post-Whisper short-clip filter: if duration < 1.5 s AND
             (transcript matches the canonical hallucination blocklist
             OR first-content-token probability < 0.6), return empty.
        """
        self._log_thread_usage("start", f"({client_id})")
        try:
            duration_s = len(audio_segment) / self.sample_rate

            # ---- Layer 1: pre-Whisper RMS gate ------------------------
            rms = float(np.sqrt(np.mean(audio_segment.astype(np.float32) ** 2)))
            rms_dbfs = 20.0 * math.log10(rms + 1e-12)
            if rms_dbfs < MIN_AUDIO_RMS_DBFS:
                print(
                    f"🔇 RMS_GATE_REJECT rms={rms_dbfs:.1f}dBFS "
                    f"dur={duration_s:.2f}s",
                    flush=True,
                )
                return ""

            if self.ext is not None:
                # OpenVINO or Nano: the same greedy decode, the language detected; no token probabilities, so the first-token
                # check below is not made (ov_whisper.py) - the RMS gate above and the blocklist below are
                with self.gpu_lock:
                    self._on_gpu()
                    text, _ = self.ext.decode(audio_segment.astype(np.float32), None, max_new_tokens=200)
                if text and duration_s < SHORT_AUDIO_DURATION_S and _normalize_for_blocklist(text) in HALLUCINATION_BLOCKLIST:
                    print(f"🚫 BLOCKLIST_REJECT text={text!r} dur={duration_s:.2f}s", flush=True)
                    return ""
                return text

            inputs = self.processor(audio_segment, sampling_rate=self.sample_rate, return_tensors="pt") # type: ignore

            with self.gpu_lock, torch.inference_mode():   # one decode on the GPU at a time (gpu_lock)
                self._on_gpu()
                input_features = inputs["input_features"].to(self.device, dtype=self.torch_dtype)
                # Note: dropped return_timestamps=True and the
                # *_threshold filters. Those filters only function in
                # HF Whisper's long-form generation path (audio > 30s),
                # AND empirically don't catch v3-turbo's "Thank you on
                # silence" failures even when active. Keeping them with
                # return_dict_in_generate also auto-enables
                # return_segments which changes .sequences into a list
                # and breaks batch_decode. Our 3-layer external defense
                # is what actually catches the failures.
                gen_out = self.whisper_model.generate( # type: ignore
                    input_features,
                    max_new_tokens=200,
                    num_beams=1,
                    do_sample=False,
                    # language=None → Whisper auto-detects the spoken
                    # language (was pinned to 'en' previously to suppress
                    # non-English hallucinations on silence; that role is
                    # now covered by the RMS gate + first-token-P gate
                    # which are both language-agnostic). Multi-language
                    # entries in HALLUCINATION_BLOCKLIST cover the rest.
                    language=None,
                    task="transcribe",
                    condition_on_prev_tokens=False,
                    temperature=0.0,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            output_ids = gen_out.sequences if hasattr(gen_out, "sequences") else gen_out
            text = self.processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip() # type: ignore

            if not text:
                return ""

            # ---- Layer 3: post-Whisper short-clip filter --------------
            # Only applied to clips below SHORT_AUDIO_DURATION_S; longer
            # clips are trusted (a real long utterance with the canonical
            # phrase as part of it shouldn't be dropped).
            if duration_s < SHORT_AUDIO_DURATION_S:
                # 3a. Blocklist match (cheap; check first)
                normalised = _normalize_for_blocklist(text)
                if normalised in HALLUCINATION_BLOCKLIST:
                    print(
                        f"🚫 BLOCKLIST_REJECT text={text!r} "
                        f"dur={duration_s:.2f}s",
                        flush=True,
                    )
                    return ""

                # 3b. First-content-token probability gate. With
                # return_timestamps=True, the generated sequence begins
                # with a timestamp token (e.g. <|0.00|>); the first
                # non-special token after it is the first SPOKEN token.
                # Its probability accurately reflects decoder confidence
                # in what the audio actually says (avg logprob does not,
                # because of autoregressive lock-in).
                scores = getattr(gen_out, "scores", None)
                if scores:
                    seq = output_ids[0]
                    n_generated = len(scores)
                    gen_start = len(seq) - n_generated
                    special_ids = set(self.processor.tokenizer.all_special_ids) # type: ignore
                    first_token_p = None
                    for i in range(n_generated):
                        tok_id = int(seq[gen_start + i].item())
                        if tok_id in special_ids:
                            continue
                        # Some timestamp tokens may not be in
                        # all_special_ids depending on tokenizer; skip
                        # any token whose decoded form is wrapped in
                        # <|...|>.
                        decoded_one = self.processor.tokenizer.decode([tok_id]) # type: ignore
                        if decoded_one.startswith("<|") and decoded_one.endswith("|>"):
                            continue
                        # Found first content token at step i.
                        logp = torch.log_softmax(scores[i][0].float(), dim=-1)[tok_id].item()
                        first_token_p = math.exp(logp)
                        break
                    if first_token_p is not None and first_token_p < FIRST_TOKEN_PROB_THRESHOLD:
                        print(
                            f"❓ FIRST_TOKEN_REJECT P={first_token_p:.3f} "
                            f"text={text!r} dur={duration_s:.2f}s",
                            flush=True,
                        )
                        return ""

            return text
        except Exception as e:
            self.logger.error(f"Transcription error: {e}")
            return ""
        finally:
            self._log_thread_usage("end", f"({client_id})")
    
    def _clip_pieces(self, pcm: np.ndarray) -> list[tuple]:
        """A clip in pieces of at most CLIP_PIECE_SECONDS (Whisper's window is 30 s), as (first sample,
        samples), cut at the pauses Silero VAD finds; a longer unbroken run is cut at the limit."""
        limit = int(CLIP_PIECE_SECONDS * self.sample_rate)
        if len(pcm) <= limit:
            return [(0, pcm)]
        if self.clip_vad_model is None:     # its own instance: the live path uses vad_model on the event loop
            self.clip_vad_model = silero_vad.load_silero_vad(onnx=self.vad_onnx)
        spans = silero_vad.get_speech_timestamps(torch.from_numpy(pcm), self.clip_vad_model,
                                                 sampling_rate=self.sample_rate, threshold=self.vad_threshold)
        if not spans:
            return []
        pieces, start, end = [], spans[0]["start"], spans[0]["start"]
        for s in spans:
            if s["end"] - start > limit and end > start:        # this span would overflow: close the piece
                pieces.append((start, end))
                start = s["start"]
            while s["end"] - start > limit:                     # one span longer than the limit
                pieces.append((start, start + limit))
                start += limit
            end = s["end"]
        pieces.append((start, end))
        pad = int(0.2 * self.sample_rate)
        return [(max(0, a - pad), pcm[max(0, a - pad):min(len(pcm), b + pad)]) for a, b in pieces if b > a]

    def _decode_piece(self, features, language: Optional[str], temperature: float, prompt: Optional[str] = None,
                      attention_mask=None):
        """The piece's text; with attention_mask given, (text, words): each word [text, start, end] in
        seconds from the piece's start, from Whisper's cross-attention alignment heads (the uncompiled
        model: the timings need the attention weights, which the compiled graph does not return)."""
        kw = dict(max_new_tokens=440, num_beams=1, task="transcribe", language=language,
                  condition_on_prev_tokens=False)
        if prompt:
            ids = self.processor.get_prompt_ids(prompt, return_tensors="pt").to(self.device)  # type: ignore
            if len(ids) > CLIP_MAX_PROMPT_TOKENS:
                raise ValueError(f"prompt is {len(ids)} tokens; at most {CLIP_MAX_PROMPT_TOKENS}")
            # the decoder holds 448 positions: start tokens + prompt + the transcript
            kw.update(prompt_ids=ids, max_new_tokens=444 - len(ids))
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature)
        else:
            kw.update(do_sample=False)
        if attention_mask is None:
            with torch.inference_mode():
                out = self.whisper_model.generate(features, **kw)  # type: ignore
            return self.processor.batch_decode(out, skip_special_tokens=True)[0].strip()  # type: ignore
        model = getattr(self.whisper_model, "_orig_mod", self.whisper_model)
        with torch.inference_mode():
            out = model.generate(features, attention_mask=attention_mask, return_token_timestamps=True, **kw)  # type: ignore
        seq, stamps = out["sequences"][0], out["token_timestamps"][0]
        text = self.processor.batch_decode(seq.unsqueeze(0), skip_special_tokens=True)[0].strip()  # type: ignore
        return text, self._words(seq, stamps)

    def _words(self, seq, stamps) -> list:
        """Tokens grouped into words (a token starting with a space starts a word): [text, start, end],
        a token's time being where it ends; a word starts where the token before it ended."""
        tok = self.processor.tokenizer  # type: ignore
        special = set(tok.all_special_ids)
        words, cur, start, end = [], "", None, None
        for i, tid in enumerate(seq.tolist()):
            if tid in special or tid >= tok.eos_token_id:
                continue
            piece = tok.decode([tid])
            if piece.startswith(" ") and cur.strip():
                words.append([cur.strip(), round(start, 3), round(end, 3)])
                cur, start = "", None
            if start is None:
                start = float(stamps[i - 1]) if i > 0 else float(stamps[i])
            cur += piece
            end = float(stamps[i])
        if cur.strip():
            words.append([cur.strip(), round(start, 3), round(end, 3)])
        return words

    def _detect_among(self, features, allowed: list) -> Optional[str]:
        """The language of a piece among `allowed` only (Whisper codes): the decoder's first step after its start token
        scores every language token; the best of the allowed ones. None when none of them is a Whisper language."""
        tok = self.processor.tokenizer  # type: ignore
        ids = {c: tok.convert_tokens_to_ids(f"<|{c}|>") for c in allowed}
        ids = {c: i for c, i in ids.items() if isinstance(i, int) and i != tok.unk_token_id}
        if not ids:
            return None
        model = getattr(self.whisper_model, "_orig_mod", self.whisper_model)   # one step: the uncompiled module
        start = torch.tensor([[model.generation_config.decoder_start_token_id]], device=features.device)
        with torch.inference_mode():
            logits = model(input_features=features, decoder_input_ids=start).logits[0, -1]
        return max(ids, key=lambda c: float(logits[ids[c]]))

    def _transcribe_clip_sync(self, pcm: np.ndarray, language: Optional[str], prompt: Optional[str] = None,
                              words: bool = False, allowed: Optional[list] = None) -> dict:
        """Whisper on one clip with the language given. Each piece is decoded greedily and,
        as in Whisper's own decoding, again at rising temperatures while the text repeats
        itself (zlib compression ratio above CLIP_MAX_COMPRESSION) or holds more words than
        the audio could (CLIP_MAX_WORDS_PER_SECOND); a piece that never passes is rejected."""
        self._log_thread_usage("start", "(clip)")
        try:
            rms = float(np.sqrt(np.mean(pcm ** 2)))
            if 20.0 * math.log10(rms + 1e-12) < MIN_AUDIO_RMS_DBFS:
                return {"text": "", "rejected": "silence"}
            texts, segments = [], []
            # OpenVINO: the clip cut to its speech (Silero VAD, CLIP_SPEECH_PAD on each side) before Whisper sees it, the
            # times given back from the clip's start (lead): a 2 s question sent with 17 s of a quiet room after it came
            # back as the question repeated until the limit, at every temperature, and was rejected (Cortex register
            # #789, 2026-12-04). The PyTorch engine decodes the clip as it is, as before. Nano's clips are cut the same
            # way (one path for the engines that are not PyTorch's).
            lead, received = 0, pcm
            if self.ext is not None:
                pcm, lead = self._speech_only(pcm)
                if pcm is None:
                    return {"text": "", "rejected": "silence"}
            if self.ext is not None and prompt and self.ext.prompt_tokens(prompt) > CLIP_MAX_PROMPT_TOKENS:
                raise ValueError(f"prompt is {self.ext.prompt_tokens(prompt)} tokens; at most {CLIP_MAX_PROMPT_TOKENS}")
            for offset, piece in self._clip_pieces(pcm):
                seconds = len(piece) / self.sample_rate
                inputs = None
                if self.ext is None:
                    inputs = self.processor(piece, sampling_rate=self.sample_rate, return_tensors="pt",  # type: ignore
                                            return_attention_mask=words)
                if language is None and allowed and self.ext is None:   # once, on the clip's first piece; the rest in that language
                    with self.gpu_lock:
                        self._on_gpu()
                        language = self._detect_among(inputs["input_features"].to(self.device, dtype=self.torch_dtype), allowed)
                    print(f"🌐 CLIP_LANGUAGE {language} among {allowed}", flush=True)
                # an engine whose decode is the same at any temperature (Nano: nano_cpp.py) is asked once
                sampling = self.ext is None or getattr(self.ext, "sampling", True)
                for temperature in (CLIP_TEMPERATURES if sampling else CLIP_TEMPERATURES[:1]):
                    with self.gpu_lock:          # one decode on the GPU at a time (gpu_lock)
                        self._on_gpu()
                        if self.ext is not None:
                            # OpenVINO: each piece detected among `allowed` when no language is given (the pipeline
                            # does not report the one it chose, so the clip's first piece cannot fix it for the rest)
                            text, piece_words = self.ext.decode(piece.astype(np.float32), language, temperature, prompt,
                                                               words=words, allowed=allowed)
                        else:
                            features = inputs["input_features"].to(self.device, dtype=self.torch_dtype)
                            mask = inputs["attention_mask"].to(self.device) if words else None
                            text = self._decode_piece(features, language, temperature, prompt, attention_mask=mask)
                    if words and self.ext is None:
                        text, piece_words = text
                    raw = text.encode("utf-8")
                    ratio = len(raw) / max(1, len(zlib.compress(raw)))
                    if ratio <= CLIP_MAX_COMPRESSION and len(text.split()) <= CLIP_MAX_WORDS_PER_SECOND * seconds + 2:
                        break
                else:
                    print(f"🔁 CLIP_REJECT repetition dur={seconds:.1f}s text={text[:80]!r}", flush=True)
                    self._keep_rejected(received, "repetition", text)
                    if words:       # with words (a long recording in parts): only this piece is lost
                        at = (offset + lead) / self.sample_rate
                        segments.append({"start": round(at, 3), "end": round(at + seconds, 3), "text": "",
                                         "words": [], "rejected": "repetition"})
                        continue
                    return {"text": "", "rejected": "repetition"}
                texts.append(text)
                if words:
                    at = (offset + lead) / self.sample_rate
                    segments.append({"start": round(at, 3), "end": round(at + seconds, 3), "text": text,
                                     "words": [[w, round(a + at, 3), round(b + at, 3)] for w, a, b in piece_words]})
            out = {"text": " ".join(t for t in texts if t), "rejected": None}
            if allowed:
                out["language"] = language                # the one detected among those asked
            if words:
                out["segments"] = segments
            return out
        except Exception as e:
            self.logger.error(f"Clip transcription error: {e}")
            return {"text": "", "rejected": f"error: {e}"}
        finally:
            self._log_thread_usage("end", "(clip)")

    def _speech_only(self, pcm: np.ndarray):
        """(the clip from its first speech to its last, CLIP_SPEECH_PAD seconds kept on each side; the samples cut from its
        start) - (None, 0) when Silero VAD finds no speech in it. Its own Silero instance, as _clip_pieces."""
        if self.clip_vad_model is None:
            self.clip_vad_model = silero_vad.load_silero_vad(onnx=self.vad_onnx)
        spans = silero_vad.get_speech_timestamps(torch.from_numpy(np.ascontiguousarray(pcm, dtype=np.float32)),
                                                 self.clip_vad_model, sampling_rate=self.sample_rate,
                                                 threshold=self.vad_threshold)
        if not spans:
            print(f"🔇 CLIP_NO_SPEECH dur={len(pcm) / self.sample_rate:.1f}s", flush=True)
            return None, 0
        pad = int(CLIP_SPEECH_PAD * self.sample_rate)
        a, b = max(0, spans[0]["start"] - pad), min(len(pcm), spans[-1]["end"] + pad)
        if b - a < len(pcm):
            print(f"✂️ CLIP_SPEECH {a / self.sample_rate:.1f}-{b / self.sample_rate:.1f}s of {len(pcm) / self.sample_rate:.1f}s", flush=True)
        return pcm[a:b], a

    def _keep_rejected(self, pcm: np.ndarray, why: str, text: str) -> None:
        """STT_KEEP_REJECTED=<folder>: a rejected clip's audio kept there (16 kHz mono WAV) with what was decoded, to replay
        the exact request (Cortex register #789: a spoken question rejected as repetition, not reproduced with synthetic
        audio). Unset: nothing kept."""
        folder = os.environ.get("STT_KEEP_REJECTED")
        if not folder:
            return
        try:
            import wave
            os.makedirs(folder, exist_ok=True)
            stem = os.path.join(folder, f"{time.strftime('%Y%m%d-%H%M%S')}-{why}")
            with wave.open(stem + ".wav", "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(self.sample_rate)
                w.writeframes((np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes())
            with open(stem + ".txt", "w", encoding="utf-8") as f:
                f.write(text + "\n")
            print(f"💾 rejected clip kept: {stem}.wav", flush=True)
        except Exception as e:  # noqa: BLE001 - a diagnostic: never in the way of an answer
            print(f"⚠️ could not keep the rejected clip: {e}", flush=True)

    def _transcribe_live_clip_sync(self, pcm: np.ndarray, language: Optional[str]) -> dict:
        """A live segment of an opt-in sender: raised to a speaking level, then the clip decoder."""
        duration_s = len(pcm) / self.sample_rate
        rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(pcm ** 2))) + 1e-12)
        if rms_db < LIVE_MIN_RMS_DBFS:
            print(f"🔇 LIVE_CLIP_SILENCE rms={rms_db:.1f}dBFS dur={duration_s:.2f}s", flush=True)
            return {"text": "", "rejected": "silence"}
        peak_db = 20.0 * math.log10(float(np.abs(pcm).max()) + 1e-12)
        gain = max(0.0, min(LIVE_TARGET_DBFS - rms_db, LIVE_PEAK_DBFS - peak_db, LIVE_MAX_GAIN_DB))
        if gain >= 1.0:
            pcm = (pcm * 10 ** (gain / 20)).astype(np.float32)
        result = self._transcribe_clip_sync(pcm, language, words=True)
        text = result.get("text") or ""
        if text and duration_s < SHORT_AUDIO_DURATION_S and _normalize_for_blocklist(text) in HALLUCINATION_BLOCKLIST:
            print(f"🚫 BLOCKLIST_REJECT text={text!r} dur={duration_s:.2f}s", flush=True)
            return {"text": "", "rejected": "blocklist"}
        return result

    async def _transcribe_async(self, audio_segment: np.ndarray, client_id: str) -> str:
        """Async wrapper for transcription."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(self.thread_pool, self._transcribe_sync, audio_segment, client_id)
    
    class _ClientTranscriber:
        """Per-client transcription state."""
        
        def __init__(self, server_instance):
            self.server = server_instance
            self.audio_buffer = []
            self.last_processed_time = 0
            self.last_check_time = 0
            # samples dropped from the front of the buffer so far: buffer position + dropped =
            # position in the client's stream (the `start`/`end` sent with each transcription)
            self.dropped = 0
            self.last_span = (0.0, 0.0)          # stream seconds of the segment last returned
            # set when the sender passes `language` in audio_data (null = detect): its segments
            # go through the clip decoder (see _transcribe_live_clip_sync); unset = as before
            self.clip = False
            self.language: Optional[str] = None
            self.pause = server_instance.silence_duration      # the silence that ends a segment
            self.min_speech = server_instance.min_speech_duration  # the shortest speech that is a segment
            self.inflight = 0                    # segments being transcribed (audio_end waits for them)
            self.last_audio = 0.0                # when audio last arrived (STTServer.busy)
            self.levels: deque = deque(maxlen=LIVE_LEVEL_WINDOW)  # opt-in: recent packet RMS levels (dBFS)
            self.peaks: deque = deque(maxlen=LIVE_PEAK_WINDOW)    # the last packets' peaks (dBFS)

        def raise_level(self, samples: np.ndarray) -> np.ndarray:
            """Opt-in senders: quiet speech raised before the VAD sees it (LIVE_LEVEL_WINDOW)."""
            if not len(samples):
                return samples
            self.levels.append(10.0 * math.log10(float(np.mean(samples.astype(np.float64) ** 2)) + 1e-12))
            self.peaks.append(20.0 * math.log10(float(np.abs(samples).max()) + 1e-12))
            gain_db = float(np.clip(min(LIVE_TARGET_DBFS - np.percentile(self.levels, 90),
                                        LIVE_PEAK_DBFS - max(self.peaks)), 0.0, LIVE_MAX_GAIN_DB))
            if gain_db < 1.0:
                return samples
            return (np.tanh(samples * 10 ** (gain_db / 20)) * 0.9).astype(np.float32)

        def _span(self, start_sample: int, end_sample: int) -> tuple:
            sr = self.server.sample_rate
            return ((self.dropped + start_sample) / sr, (self.dropped + end_sample) / sr)

        def add_audio(self, samples):
            """Add audio samples to the per-client rolling buffer.

            Two-phase trim:
              1. Drop audio that's already been emitted as a transcribed
                 segment. last_processed_time is the buffer-coordinate
                 END time of the most recently processed VAD segment;
                 everything before it is safe to discard. After the drop
                 we rebase last_processed_time to 0 so the buffer is
                 always in current coordinates.
              2. Hard safety cap at MAX_BUFFER_SECONDS to bound memory
                 and VAD compute on pathologically continuous speech
                 (no silence_duration-long pause within this window).
                 Reaching this cap re-introduces the original "drop the
                 front of the unprocessed audio" behaviour, but only at
                 the extreme tail (>60s of continuous speech) instead of
                 the previous 10s.

            Replaces the old "always keep only last 10s" rebase that
            silently truncated any utterance longer than ~10 seconds.
            """
            self.audio_buffer.extend(samples)
            self.last_audio = time.time()

            # Phase 1: drop already-processed audio.
            if self.last_processed_time > 0:
                n_processed = int(self.last_processed_time * self.server.sample_rate)
                if 0 < n_processed <= len(self.audio_buffer):
                    self.audio_buffer = self.audio_buffer[n_processed:]
                    self.dropped += n_processed
                    self.last_processed_time = 0.0

            # Phase 2: safety cap.
            max_samples = self.server.sample_rate * MAX_BUFFER_SECONDS
            if len(self.audio_buffer) > max_samples:
                excess = len(self.audio_buffer) - max_samples
                self.audio_buffer = self.audio_buffer[excess:]
                self.dropped += excess
                # last_processed_time is already 0 from Phase 1; nothing
                # else to adjust.
        
        def done_before(self, start_time: float) -> bool:
            """Whether a VAD segment starting at start_time (buffer seconds) was already emitted. After a
            segment the buffer is cut at its end and restarts at 0, so speech that runs straight on starts
            at 0.0: counted as done by `<=`, it was never emitted, the buffer filled to MAX_BUFFER_SECONDS
            and dropped it from the front (a phone recording: 16 s lost at audio_end; measured 2026-09-30).
            `<` for every sender since 2026-10-02 (before, only opt-in senders): a segment that was emitted
            always starts before the mark, so `<` never emits one twice."""
            return start_time < self.last_processed_time

        def should_check_for_segments(self) -> bool:
            """Rate limit segment checking."""
            current_time = time.time()
            if current_time - self.last_check_time >= self.server.processing_interval:
                self.last_check_time = current_time
                return True
            return False
        
        def get_ready_segment(self) -> Optional[np.ndarray]:
            """Get speech segment if ready for processing."""
            if not self.should_check_for_segments():
                return None
                
            if len(self.audio_buffer) < self.server.sample_rate * 1.0:
                return None
            
            # Run VAD
            audio_tensor = torch.FloatTensor(self.audio_buffer)
            
            try:
                with torch.no_grad():
                    segments = silero_vad.get_speech_timestamps(
                        audio_tensor,
                        self.server.vad_model,
                        sampling_rate=self.server.sample_rate,
                        threshold=self.server.vad_threshold,
                        min_speech_duration_ms=int(self.min_speech * 1000),
                        min_silence_duration_ms=int(self.pause * 1000)
                    )
            except Exception:
                return None
            
            if not segments:
                return None
            
            # Find first ready segment
            buffer_duration = len(self.audio_buffer) / self.server.sample_rate
            
            for segment in segments:
                start_sample = segment['start']
                end_sample = segment['end']
                
                start_time = start_sample / self.server.sample_rate
                end_time = end_sample / self.server.sample_rate
                
                # Skip if already processed
                if self.done_before(start_time):
                    continue
                
                # Check for enough silence
                silence_after = buffer_duration - end_time
                
                if silence_after >= self.pause:
                    duration = (end_sample - start_sample) / self.server.sample_rate
                    if duration >= self.min_speech:
                        audio_data = np.array(self.audio_buffer[start_sample:end_sample])
                        self.last_processed_time = end_time
                        self.last_span = self._span(start_sample, end_sample)
                        return audio_data

            # Force-flush safety net: the buffer is at/near the hard cap and no
            # segment was silence-terminated (continuous speech with no
            # >= silence_duration gap). Emit the first unprocessed speech
            # segment anyway so the buffer drains instead of pinning at the
            # cap — which otherwise pegs VAD on a full 30s buffer every
            # interval, stalls all transcription for this client, and starves
            # the event loop. Coarser (segment isn't silence-terminated) but
            # far better than never transcribing.
            if buffer_duration >= MAX_BUFFER_SECONDS - 1.0:
                for segment in segments:
                    start_sample = segment['start']
                    end_sample = segment['end']
                    start_time = start_sample / self.server.sample_rate
                    end_time = end_sample / self.server.sample_rate
                    if self.done_before(start_time):
                        continue
                    duration = (end_sample - start_sample) / self.server.sample_rate
                    if duration >= self.min_speech:
                        if self.clip:
                            end_sample = self.quiet_cut(start_sample, end_sample)
                            end_time = end_sample / self.server.sample_rate
                        audio_data = np.array(self.audio_buffer[start_sample:end_sample])
                        self.last_processed_time = end_time
                        self.last_span = self._span(start_sample, end_sample)
                        print(
                            f"[DIAG] FORCE-FLUSH at {buffer_duration:.1f}s cap: "
                            f"emitting {duration:.1f}s segment (no trailing silence)",
                            flush=True,
                        )
                        return audio_data

            return None

        def quiet_cut(self, start_sample: int, end_sample: int) -> int:
            """Opt-in senders: where to end a segment forced out by the buffer cap (nobody paused): the
            middle of the quietest LIVE_CUT_QUIET_SEC within the last LIVE_CUT_SEARCH_SEC, not wherever the
            cap fell. Cut mid-word, Whisper lost the words around the cut and often the start of the next
            segment (a second reader's 5 s, measured 2026-09-30)."""
            sr = self.server.sample_rate
            win, lo = int(LIVE_CUT_QUIET_SEC * sr), max(start_sample + sr, end_sample - int(LIVE_CUT_SEARCH_SEC * sr))
            if end_sample - lo <= win:
                return end_sample
            x = np.asarray(self.audio_buffer[lo:end_sample], dtype=np.float64) ** 2
            csum = np.concatenate([[0.0], np.cumsum(x)])
            energy = csum[win:] - csum[:-win]
            return lo + int(np.argmin(energy)) + win // 2

        def remaining_segments(self) -> list:
            """Every unprocessed speech segment left in the buffer, with its stream span, whatever
            the silence after it (the sender has ended its audio: `audio_end`). Empties the buffer."""
            buf = self.audio_buffer
            self.audio_buffer, out = [], []
            if len(buf) < self.server.sample_rate * self.min_speech:
                self.dropped += len(buf)
                return out
            with torch.no_grad():
                segments = silero_vad.get_speech_timestamps(
                    torch.FloatTensor(buf), self.server.vad_model, sampling_rate=self.server.sample_rate,
                    threshold=self.server.vad_threshold,
                    min_speech_duration_ms=int(self.min_speech * 1000),
                    min_silence_duration_ms=int(self.pause * 1000))
            for seg in segments:
                if self.done_before(seg["start"] / self.server.sample_rate):
                    continue
                out.append((np.array(buf[seg["start"]:seg["end"]]), self._span(seg["start"], seg["end"])))
            self.dropped += len(buf)
            self.last_processed_time = 0.0
            return out
    
    async def start(self):
        """Start the server."""
        if not self.whisper_model and not self.ext:
            await self.initialize()
        
        print(f"🟢 Server listening on {self.host}:{self.port}")
        asyncio.create_task(self._lease_watch())
        
        # Create and configure uvicorn server
        config = uvicorn.Config(
            self.app,
            host=self.host,
            port=self.port,
            log_level="warning"  # Set to warning to reduce uvicorn noise
        )
        self.server = uvicorn.Server(config)
        
        if self.enable_logging:
            print("🚀 Ready for real-time transcription")
        
        # Start the server
        await self.server.serve()
    
    async def stop(self):
        """Stop the server and cleanup resources."""
        if self.server:
            self.server.should_exit = True
        
        if self.thread_pool:
            self.thread_pool.shutdown(wait=True)
        
        print("🛑 Server stopped")
    
    async def run_forever(self):
        """Start server and run indefinitely."""
        try:
            await self.start()
        except KeyboardInterrupt:
            print("🛑 Shutting down...")
        finally:
            await self.stop()

# Example usage and callback function
def on_speech_transcribed(text: str, client_id: str, duration: float):
    """
    Callback function called when speech is transcribed.
    This is where you'd integrate with your LLM chatbot.
    """
    print(f"📞 CALLBACK: Client {client_id} said: '{text}' ({duration:.1f}s)")
    
    # 1. Send the text to the LLM
    # 2. Get the LLM response
    # 3. Convert LLM response to speech (TTS)
    # 4. Send audio back to client or play locally

# Example standalone usage
async def main():
    
    """
    server = STTServer(
        model_path="/stt_server/data/models/whisper-large-v3-turbo",
        port=2700,
        on_transcription=on_speech_transcribed,  # Callback function
        silence_duration=0.8,
        enable_logging=True
    )
    """

    try:
        server = STTServer.from_config(str(Path.cwd()) + "/data/configuration/stt.server.settings.json")
        # Assign the callback function
        server.on_transcription = on_speech_transcribed 
        await server.run_forever()

    except:
        print("Error loading configuration from " + str(Path.cwd()) + "/data/configuration/stt.server.settings.json")
    
    
if __name__ == "__main__":
    asyncio.run(main())
