"""Cohere Transcribe 2 Nano on transcribe.cpp (STT_MODEL=nano): the engine for the 450M-parameter model that reads far
speech better than Whisper large-v3-turbo and holds a quarter of its memory. One GGUF file per device: 8-bit weights
on an NVIDIA card (the CUDA build of transcribe.cpp in stt_server.Dockerfile), 4-bit weights on a CPU (the PyPI
wheel: the laptop, a CPU-only server).

Measured 2026-12-08 (Cortex memory note cohere-transcribe-nano-assessment; lab ~/env/labs/cohere_transcribe):
- 11 recordings with known text: the 8-bit file within one word of the PyTorch model on every file; far speech
  28.6% word errors against Whisper's 52.4% (Portuguese), 7.8% against 14.1% (English); clean speech level with it.
- RTX 4090: about 1.2 GiB of the card against Whisper's 4.7-5.1 GiB here; a 44 s recording with word times in ~0.6 s.
- The laptop (Core Ultra 7 268V): the 4-bit file on 4 threads reads an 11.8 s clip in ~0.5 s, ~100 MB of process
  memory and the 335 MB file mapped; 8 threads are slower than 4 (4 fast cores + 4 slow ones): STT_THREADS.
- A segment cut at its first word is read right with no silence before it (ov_whisper.py LEAD is Whisper's only).

What stt_server asks of an engine (ov_whisper.py), and how it is given here:
    decode(pcm, language, temperature, prompt, words, allowed) -> (text, words or None)
- language: a code the model knows ("pt") or None: the model reads the language from the audio itself. It does not
  say which one it read, and it cannot be held to a list: `allowed` is not used and stt_server answers no "language".
  A code the model does not know is decoded as None.
- temperature: not used - the decode is greedy and gives the same text every time (`sampling` False: stt_server does
  not try again at a higher temperature).
- prompt: not used (the model has no vocabulary or context input).
- words: each word [text, start, end] in seconds from the audio's start.
The repetition the runtime's own guard stops is returned as far as it went; stt_server's checks judge it.

Punctuation: on some recordings of a poem read aloud the model writes the words right and leaves the commas and full
stops out (2-4 marks in 100 words where 14-18 are due), and which recordings changes with a few tenths of a second
at the audio's start. Measured 2026-12-08 on four such recordings (Cortex register #824): the same with the PyTorch
model, with the audio whole or cut to its speech with any pad, louder or quieter, the language given or not; the
model has no punctuation switch (`supports("pnc")` False). Conversations and a 10-minute talk kept theirs in every cut.

The card's memory (measured 2026-12-08, RTX 4090, the 8-bit file): ~900 MiB with the model loaded, up to ~980 while
decoding; unload() gives back the model's ~500 and leaves the CUDA context's ~400, which only the process ending
gives back - stt_server starts its process again for a lease (as for PyTorch's Whisper). Asking whether a card
answers (available) opens nothing on it.

The library: TRANSCRIBE_LIBRARY names the CUDA build, which needs the NVIDIA driver's libcuda to load at all; in a
container started without a card the binding is loaded again with the CPU library of its own package.
"""
from __future__ import annotations

import gc
import os
import threading
import time

import sys

import numpy as np

SAMPLE_RATE = 16000


def _binding():
    """transcribe_cpp, with the library that loads here: TRANSCRIBE_LIBRARY's, else the binding's own (CPU)."""
    try:
        import transcribe_cpp
        return transcribe_cpp
    except OSError as e:                # the CUDA build without the driver's libcuda: no card in this container
        if not os.environ.get("TRANSCRIBE_LIBRARY"):
            raise
        print(f"⚠️ {os.environ['TRANSCRIBE_LIBRARY']} does not load here ({e}): the CPU library instead", flush=True)
        del os.environ["TRANSCRIBE_LIBRARY"]
        for name in [n for n in sys.modules if n == "transcribe_cpp" or n.startswith("transcribe_cpp.")]:
            del sys.modules[name]
        import transcribe_cpp
        return transcribe_cpp


def available(device: str) -> str | None:
    """None when Nano can run on `device` ("gpu" | "cpu") in this image; else why not, in words."""
    try:
        tc = _binding()
    except Exception as e:  # noqa: BLE001 - no binding, no library, a library built for another binding
        return f"transcribe.cpp is not in this image ({type(e).__name__}: {e})"
    if device == "gpu" and not tc.backend_available("cuda"):
        return "transcribe.cpp here has no CUDA backend, or no NVIDIA card answers"
    return None


class NanoCpp:
    sampling = False                    # one greedy decode: a higher temperature changes nothing

    def __init__(self, model_file: str, device: str = "cpu", threads: int = 0, load: bool = True):
        """load False: nothing read and nothing opened on the card until load() or the first decode (stt_server
        started again by a lease's release)."""
        _binding()                      # raises here when the image has no transcribe.cpp (stt_server falls back)
        if not os.path.isfile(model_file):
            raise FileNotFoundError(f"no Nano model file {model_file}")
        why = available(device)
        if why:
            raise RuntimeError(why)
        self.path = model_file
        self.device = "GPU" if device == "gpu" else "CPU"
        self.threads = max(0, int(threads or 0))
        self.model = None
        self.session = None
        self.languages: set = set()
        self._lock = threading.Lock()
        if load:
            self.load()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> float:
        """The model on its device; the seconds it took (0 when it was loaded)."""
        with self._lock:
            if self.model is not None:
                return 0.0
            tc = _binding()
            t = time.time()
            self.model = tc.Model(self.path, backend="cuda" if self.device == "GPU" else "cpu")
            self.session = self.model.session(n_threads=self.threads)
            self.languages = set(self.model.capabilities.languages)
            dt = time.time() - t
        print(f"🧠 Nano (transcribe.cpp): {os.path.basename(self.path)} on {self.device} in {dt:.1f} s", flush=True)
        return dt

    def unload(self) -> None:
        """Its memory back (the card's when it runs there); load() reads the file again."""
        with self._lock:
            session, model, self.session, self.model = self.session, self.model, None, None
            if session is not None:
                session.close()
            if model is not None:
                model.close()
        gc.collect()

    def prompt_tokens(self, prompt: str) -> int:
        return 0                        # no prompt is sent to this model

    def decode(self, pcm: np.ndarray, language: str | None, temperature: float = 0.0, prompt: str | None = None,
               words: bool = False, allowed: list | None = None, max_new_tokens: int = 440) -> tuple[str, list | None]:
        if self.model is None:
            self.load()
        tc = _binding()
        audio = np.ascontiguousarray(pcm, dtype=np.float32)
        code = language if language in self.languages else None
        try:
            result = self.session.run(audio, language=code, timestamps="word" if words else "none")
        except tc.OutputTruncated as e:      # the runtime's repetition guard, or its length limit: what it had
            result = e.partial_result
            if result is None:
                raise
        text = (result.text or "").strip()
        if not words:
            return text, None
        return text, [[w.text.strip(), round(w.t0_ms / 1000, 3), round(w.t1_ms / 1000, 3)]
                      for w in result.words if w.text.strip()]
