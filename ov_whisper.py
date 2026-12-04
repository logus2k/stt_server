"""Whisper on OpenVINO (STT_ENGINE=openvino; stt_server.ov.Dockerfile): the engine for a machine without CUDA - an
Intel GPU (the Arc of Core Ultra laptops, device "GPU") or the CPU of a CPU-only server (device "CPU").

Measured on the laptop (Core Ultra 7 268V, Arc 140V, WSL2; 2026-12-03, Cortex register #784 and its
documentation/openvino-whisper-2026-12-03.md): two 11.8 s Portuguese clips, Intel's converted
OpenVINO/whisper-large-v3-turbo-int8-ov with OpenVINO GenAI 2026.5 - 0.41 s on the Arc, 3.8-4.4 s on the CPU, against
7.4-8.9 s for the PyTorch engine on the same CPU, the same text word for word. int4 lost words; fp16 is slower than
int8 on both devices. A model converted here with optimum-cli (optimum-intel 2.3, transformers 5.15) decoded only
"!!!!": use Intel's converted model.

What stt_server asks of an engine, and how it is given here:
    decode(pcm, language, temperature, prompt, words, allowed) -> (text, words or None)
- language: a Whisper code ("pt") or None to detect; `allowed`: detection held to those codes (the pipeline's
  lang_to_id narrowed - measured: with "pt" left out, the Portuguese clip came back in English).
- temperature > 0: sampled, as the PyTorch engine's fallback after a repetition.
- prompt: the pipeline's initial_prompt (at most CLIP_MAX_PROMPT_TOKENS, checked by the caller's limit).
- words: each word [text, start, end] in seconds from the clip's start (the pipeline is built with word_timestamps,
  which costs nothing measurable when they are not asked for).
Every decode is given LEAD seconds of silence before the audio, its words' times taken back by as much: a segment cut
at its first word by the live VAD (a clip with no silence before its speech starts at 0.3 s) was read "em aspecto a
atrezes" for "Em aspecto há três" by int8 and fp16, on the GPU and the CPU, and right with 200 ms of silence before it
(measured 2026-12-04, stt_server/data/openvino-test/onset_probe.py) - the PyTorch engine read the cut segment right.

Not given: the decoded tokens' probabilities - the live path's first-token check on short segments (stt_server
FIRST_TOKEN_PROB_THRESHOLD) is not made with this engine; the RMS gate and the blocklist still are. Nor the language a
detection chose (the pipeline does not report it).
"""
from __future__ import annotations

import gc
import os
import threading
import time

import numpy as np

LEAD = 0.2                          # seconds of silence before every decoded audio (see above)
SAMPLE_RATE = 16000


class OvWhisper:
    def __init__(self, model_dir: str, device: str = "CPU"):
        import openvino_genai  # noqa: F401 - raises here when the image has no OpenVINO (stt_server falls back)
        self.path = model_dir
        self.device = device.upper()
        self.pipe = None
        self.lang_ids: dict = {}
        self._lock = threading.Lock()
        if not os.path.isfile(os.path.join(model_dir, "openvino_encoder_model.xml")):
            raise FileNotFoundError(f"no OpenVINO Whisper model in {model_dir} (openvino_encoder_model.xml)")
        self.load()

    @property
    def loaded(self) -> bool:
        return self.pipe is not None

    def load(self) -> float:
        """The pipeline compiled for the device; the seconds it took (0 when it was loaded)."""
        with self._lock:
            if self.pipe is not None:
                return 0.0
            import openvino_genai as og
            t = time.time()
            self.pipe = og.WhisperPipeline(self.path, self.device, word_timestamps=True)
            self.lang_ids = dict(self.pipe.get_generation_config().lang_to_id)
            dt = time.time() - t
        print(f"🧠 OpenVINO Whisper: {os.path.basename(self.path.rstrip('/'))} on {self.device} in {dt:.1f} s", flush=True)
        return dt

    def unload(self) -> None:
        """Its memory back (host, and the GPU's when it runs there); load() compiles it again."""
        with self._lock:
            self.pipe = None
        gc.collect()

    def prompt_tokens(self, prompt: str) -> int:
        ids = self.pipe.get_tokenizer().encode(prompt).input_ids
        return int(np.asarray(ids.data).size)

    def decode(self, pcm: np.ndarray, language: str | None, temperature: float = 0.0, prompt: str | None = None,
               words: bool = False, allowed: list | None = None, max_new_tokens: int = 440) -> tuple[str, list | None]:
        if self.pipe is None:
            self.load()
        cfg = self.pipe.get_generation_config()
        cfg.task = "transcribe"
        cfg.max_new_tokens = max_new_tokens
        token = f"<|{language}|>" if language else None
        cfg.language = token if token in self.lang_ids else None
        narrowed = {k: v for k, v in self.lang_ids.items() if k[2:-2] in (allowed or [])}
        cfg.lang_to_id = narrowed if cfg.language is None and narrowed else self.lang_ids
        cfg.do_sample = temperature > 0
        if temperature > 0:
            cfg.temperature = float(temperature)
        if prompt:
            cfg.initial_prompt = prompt
        cfg.word_timestamps = bool(words)
        audio = np.concatenate([np.zeros(int(LEAD * SAMPLE_RATE), np.float32), np.asarray(pcm, dtype=np.float32)])
        result = self.pipe.generate(audio.tolist(), cfg)
        text = (result.texts[0] if result.texts else "").strip()
        if not words:
            return text, None
        return text, [[w.word.strip(), round(max(0.0, float(w.start_ts) - LEAD), 3), round(max(0.0, float(w.end_ts) - LEAD), 3)]
                      for w in (result.words or []) if w.word.strip()]
