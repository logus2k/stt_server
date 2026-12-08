# Real-Time Speech-to-Text (STT) Server

A high-performance server for real-time, low-latency Speech-to-Text transcription. This project uses the powerful [Whisper Large v3 Turbo](https://huggingface.co/openai/whisper-large-v3-turbo) model combined with [Silero Voice Activity Detection (VAD)](https://github.com/snakers4/silero-vad) to efficiently process audio streams delivered via [Socket.IO](https://socket.io/).

The server leverages an asynchronous architecture [(Uvicorn/ASGI)](https://uvicorn.dev/) and a multi-threading approach to handle the synchronous nature of the machine learning model, ensuring non-blocking performance while transcribing.

## Features

* **Real-Time Streaming:** Transcribes audio data streamed continuously from clients via Socket.IO.
* **Voice Activity Detection (VAD):** Uses Silero VAD to intelligently segment audio, detecting complete phrases based on silence duration before sending them to Whisper for transcription.
* **Asynchronous Performance:** Built on `uvicorn` and `python-socketio` for high concurrency and efficient handling of multiple simultaneous clients.
* **Whisper Integration:** Utilizes the Hugging Face `transformers` library to run the Whisper model for state-of-the-art accuracy.
* **Configurable:** Supports loading server and model parameters from a JSON configuration file.
* **Callback System:** Provides a Python callback hook for immediate integration with backend logic (e.g., an LLM or chatbot).

---

## Technology Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **STT Model** | Whisper | State-of-the-art speech recognition model. |
| **VAD** | Silero VAD | Used for accurate voice activity detection and segmentation. |
| **Server Framework** | Uvicorn / ASGI | High-performance asynchronous server to host the application. |
| **Real-Time I/O** | python-socketio | Handles WebSocket communication for streaming audio data. |
| **ML Libraries** | PyTorch, Transformers, Accelerate | Core libraries for model loading and inference. |

---

## Installation and Setup

Follow these steps to set up the server environment and run the application.

### 1. Clone the repository

```bash
git clone [https://github.com/logus2k/stt_server.git](https://github.com/logus2k/stt_server.git)
cd stt_server
```

### 2\. Set up the Python Environment

It is highly recommended to use a virtual environment.

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows, use: venv\Scripts\activate
```

### 3\. Install Dependencies

Install all necessary packages, including `transformers`, `uvicorn`, and `python-socketio`.

```bash
pip install --upgrade pip 
pip install transformers accelerate python-socketio uvicorn silero-vad
```

### 4\. Model Setup

The server is configured to load a model (default: `whisper-large-v3-turbo`). Ensure your model weights are accessible at the path specified in your configuration file or the default server settings.

-----

## Usage

### 1\. Configuration (Optional)

You can customize the server by creating a configuration file named `stt.server.settings.json` in a path accessible by the server (e.g., `data/configuration/stt.server.settings.json` if using the example `main()` block).

Example `stt.server.settings.json` (using default values):

```json
{
    "model_path": "models/whisper-large-v3-turbo",
    "port": 2700,
    "host": "0.0.0.0",
    "silence_duration": 0.8,
    "min_speech_duration": 0.4,
    "vad_threshold": 0.4
}
```

### 2\. Run the Server

Execute the main server file to start the application. The server will automatically load the models (if not already loaded) and begin listening.

```bash
python stt_server.py
```

The server will typically start on `http://0.0.0.0:2700`.

-----

## Client-Server Protocol (Socket.IO Events)

Clients communicate with the server using standard Socket.IO events:

| Event Name | Direction | Payload | Description |
| :--- | :--- | :--- | :--- |
| `audio_data` | Client -\> Server | `bytes` or `{'audioData': bytes, 'clientId': str, 'language'?: str or None, 'pause'?: float}` | Stream raw PCM16 (16kHz) audio data. Passing `language` (a Whisper code such as `pt`, or null to detect) opts the clientId into the **clip decoder** (see below); without it the stream is handled as before. |
| `transcription` | Server -\> Client | `{'text': str, 'duration': float, 'client_id': str, 'start': float, 'end': float, 'rejected'?: str or None, 'words'?: [[text, start, end], ...], ...}` | A confirmed speech segment has been transcribed. `start`/`end`: its place in the sender's stream (seconds from its first audio); segments can finish out of order. Opt-in senders also get `words`: each word with its time in the stream (for giving each word its speaker). Legacy senders get each one twice (the clientId's room and their own socket); opt-in senders once, including rejected segments (empty text, `rejected` set). |
| `audio_end` | Client -\> Server (with ack) | `{'clientId': str}` → `{'segments': int}` | The audio has ended: segments being transcribed finish, the speech still in the buffer is transcribed without waiting for a pause, and the ack comes once all are sent. |
| `subscribe_transcripts` | Client -\> Server | `{'clientId': str}` | Allows a monitoring client (e.g., an LLM Assistant) to receive all transcripts for a specific user ID. |
| `cleanup_client` | Client -\> Server | `{'clientId': str}` | Request the server to clear the audio buffer for a specific client session. |
| `transcribe` | Client -\> Server (with ack) | `{'audio': bytes, 'language': str or None}` → `{'text': str, 'rejected': str or None}` | Transcribe one finished clip (PCM16 16 kHz mono, e.g. a speaker turn; up to 32 MB). The language is fixed (Whisper code such as `pt`), or None to detect it. Clips over 28 s are cut at VAD pauses. Each piece is decoded greedily, then again at rising temperatures while the text repeats itself (zlib ratio > 2.4) or holds more than 6 words/s. `rejected` is `silence`, `repetition` or an error. Optional `'words': true`: the answer also has `segments`, each `{start, end, text, words: [[text, start, end], ...]}` in seconds from the clip's start, and a piece that keeps looping is dropped alone instead of rejecting the whole clip. Optional `'prompt'`: text Whisper takes as preceding context, at most 200 tokens, e.g. a vocabulary. Measured on meeting clips, a 12-name glossary fixed a few spellings but invented one and did not reduce errors overall, so Cortex does not send one. Used by Cortex (diarization/refine.py). The live `audio_data` path is unaffected. |

-----

### Live clip decoder (opt-in: `language` in `audio_data`)

Used by Cortex's live transcript (Settings > Transcription > Live transcript: Whisper). For such a clientId:

- **Quiet speech is raised before the VAD.** Each packet is raised so the 90th-percentile packet level of
  the last ~30 s reaches -20 dBFS. The gain is at most 40 dB, never lowers the audio, and is capped by
  the loudest peak of the last ~1 s. A soft limiter follows.
- **Segments end after a longer pause** (`pause`, default 0.8 s; Cortex sends 1.5 s) and hold at least
  1 s of speech. That removes the 0.3–0.7 s noise segments Whisper turned into "Obrigado." or "Nossa.".
- **Each segment is decoded like `transcribe`:** the language is fixed, with temperature fallback on
  repetition and impossible speech rates.
- **Word times.** Each word gets a time from Whisper's cross-attention alignment heads, decoded on the
  uncompiled model (the timings need the attention weights). That's ~2.9 s for a 28 s segment on the
  GPU, instead of ~0.9 s. Word ends are accurate to about 0.3 s (measured against a reading's pauses);
  a word's start is where the previous word ended, so a pause is counted in the next word.
- **Forced cuts at a quiet point.** A segment forced out at the 30 s buffer cap (nobody paused) is cut
  at the quietest 0.3 s of its last 4 s, not wherever the cap fell. Cut mid-word, Whisper lost the words
  around the cut and the next segment's start (5 s of a second reader).
- **A segment that starts exactly where the last one ended** (speech running on) is transcribed. The
  legacy path counts it as already done, and loses it when the buffer reaches its 30 s cap.

Measured 2026-09-30, recordings streamed in real time:

| recording | errors, before (legacy live path) | errors, opt-in |
| --- | --- | --- |
| a sonnet read into a phone (99 words) | 2% | 2% |
| the same, another reader, −49 dBFS | 100%, all dropped as silence | 2% |
| a TV across a room, −60 dBFS | nothing transcribed | 76 s transcribed, coherent |

The speech that ran straight on after a 29 s segment (a phone recording's last 16 s) was lost before the
`<` fix. It now comes back at `audio_end`, 0.7 s after it is sent.

Known limits:
- Whisper sometimes returns only part of a long segment of raised background noise (up to 29 s when
  nobody pauses): a TV segment came back as dots.
- In continuous multi-speaker talk a segment spans several speakers.

### Connections and cleanup

A connection's per-clientId buffers are freed when it disconnects, unless another connection still sends
under the same clientId. Before 2026-09-30 they were keyed by clientId but deleted by connection id, so
they were never freed, and a sender that reconnected under the same clientId had the old connection's
leftover audio transcribed into its new session.

## License

This project is licensed under the **Apache License 2.0**.

---
## Releasing the GPU

Another application may ask for the card's memory back for a while (Cortex does while it ingests documents, when its
setting *Free the speech services' GPU during document ingestion* is on). Released, Whisper (≈1.8 GB of the card; back in 0.25 s) waits in host memory. The
service keeps running: a transcription that arrives meanwhile brings the model back first and is served, slower by that reload,
never refused. A release is a **lease**: it lapses after `minutes` (1-120, default 10) and the model comes back by
itself, so a caller that died cannot leave it away; releasing again renews it.

Since 2026-11-17 (Cortex register #468) a release with the model on the card **starts the process again** in its place (same pid, same command; `os.execv`), the lease in its environment: it comes up with the model in host memory and **no CUDA context** - a live context alone holds ~440 MiB of the card, which moving the model to the host never gave back - unless a live session is connected (audio streaming): then the process stays and Whisper waits in host memory, as before. The answer says `restarting: true`; the service is unreachable for the seconds the start takes, and a connected socket is dropped (its client reconnects). The next request, `/admin/load` or the lapse brings the model to the GPU.

| Route | What |
| --- | --- |
| `POST /admin/release` `{"reason", "minutes", "by"}` | waits for the work in flight, gives the model's memory and the context back (the process starts again; see above), answers `{state, freed_mib, restarting, lease, gpu_mib}` |
| `POST /admin/load` | the model back now; the lease closed |
| `GET /admin/state` | `{state: loaded\|released, lease: {until, reason, by, seconds_left}, gpu_mib, model, on, engine, choices}` |
| `POST /admin/engine` `{"model", "device"}` | another model or device (see "Model and device") |

Every route needs the header `X-Admin-Secret` equal to `SPEECH_ADMIN_SECRET`, which `docker-compose.yml` reads
from `./.env` (git-ignored; generate one with `python3 -c 'import secrets; print(secrets.token_urlsafe(32))'`).
Without it the routes do not exist (404). Give the same value to the caller (Cortex: `CORTEX_STT_ADMIN_SECRET`
in its `.env`, upper case). Port 2700 is published on the host: the secret is what protects the routes.

Check against the running service (about 2 minutes; it leaves the model loaded):

```bash
set -a; . ./.env; set +a
docker run --rm --network logus2k_network -e SPEECH_ADMIN_SECRET -v "$PWD/tests:/t:ro" -v <a 16 kHz mono wav>:/clip.wav:ro --entrypoint python cortex:0.2 /t/release_check.py
```

## Model and device

The service serves one of two models, on the card or on the CPU:

| `STT_MODEL` | What | `STT_DEVICE=gpu` | `STT_DEVICE=cpu` |
| --- | --- | --- | --- |
| `nano` (the default in `docker-compose.yml`) | Cohere Transcribe 2 Nano on [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) 0.6.0 (`nano_cpp.py`) | NVIDIA card (CUDA), the 8-bit file | the 4-bit file |
| `whisper` | Whisper large-v3-turbo | PyTorch on an NVIDIA card; OpenVINO on an Intel GPU (the `-ov` image) | PyTorch, or OpenVINO in the `-ov` image |

- **At start:** `STT_MODEL` and `STT_DEVICE` (unset: Whisper, and the card when there is one). A choice that cannot
  load (no transcribe.cpp in the image, no model file, no card) is said in the log and Whisper serves.
- **While running:** `POST /admin/engine {"model", "device", "force"?}` (the admin secret, as below). The process starts
  again in its place with the choice (about 5 s; connected sockets are dropped and their clients reconnect). Answers
  `{ok, restarting}`; `409 {busy: true}` while audio is being transcribed or was received in the last 5 s, unless
  `force`; `400` for a choice this image cannot serve here. A restart of the *container* comes back to its environment:
  Cortex keeps the administrator's choice (Settings > Recordings > Speech recognition model) and asks again.
- **What can be chosen here:** `GET /admin/state` answers `model`, `on` (`gpu` | `cpu`), `engine` (`torch` |
  `openvino` | `transcribe.cpp`) and `choices: {available: [{model, device}], unavailable: {"nano/gpu": why}}`.
- **Nano's files:** `data/models/cohere-transcribe-2.0-nano-gguf/cohere-transcribe-2.0-nano-Q8_0.gguf` (card) and
  `...-Q4_K_M.gguf` (CPU); `STT_NANO_DIR`, `STT_NANO_FILE_GPU`, `STT_NANO_FILE_CPU` name others.
- **Nano's CPU threads:** `STT_THREADS` (0: the runtime chooses). On a laptop with 4 fast and 4 slow cores, 4 was
  faster than 8. On a busy machine a fixed 4 held up better than the runtime's choice (a 44 s clip in 4.5 s against
  11-12 s with ten other cores at work, 2026-12-08); idle, both take 1.3-1.7 s.
- **The image** (`stt_server.Dockerfile`) builds transcribe.cpp with CUDA (about 10 minutes the first time) because the
  published CUDA package is empty at 0.6.0. Started without a card, the container loads the binding's CPU library.
- **What differs with Nano:** no prompt or vocabulary (ignored); a clip with no language given is read in the language
  the model hears and none is reported; one decode per piece (the decode is the same at any temperature). On some
  recordings of a poem read aloud it writes the words right and leaves most punctuation out (`nano_cpp.py`).
- **Voice detection's threads:** Silero VAD keeps PyTorch's one thread unless PyTorch's Whisper runs on a CPU (then
  every core, or `STT_TORCH_THREADS`): with every core Silero was 8 times slower and a live session lost its socket.

Measured on an RTX 4090 with a 44 s Portuguese recording (`tests/engine_check.py`, 2026-12-08): Nano on the card
0.8-1.2 s and ~900 MiB of the card (Whisper: 0.9-1.7 s, 4.7-5.1 GiB while decoding); Nano on the CPU 1.3-1.7 s.
A release (below) gives all of Nano's memory on the card back, its context included: the process starts again.

## OpenVINO (a machine without an NVIDIA card)

Whisper can run on OpenVINO instead of PyTorch: on an Intel GPU (the Arc of Core Ultra laptops) or on the CPU of a
CPU-only server. The NVIDIA machines are not concerned: their image (`stt_server.Dockerfile`, `stt_server:1.0`) has no
OpenVINO, and without `STT_ENGINE=openvino` the server runs PyTorch as before.

- **Image:** `docker build -f stt_server.ov.Dockerfile -t stt_server:1.0-ov .` (Ubuntu 24.04, Intel's GPU runtime,
  OpenVINO GenAI 2026.5, PyTorch's CPU build for Silero VAD). Cortex's `deploy/gpu/none.yml` and `gpu/intel.yml` use it.
- **Model:** Intel's converted Whisper, in `data/models/whisper-large-v3-turbo-int8-ov`:
  `huggingface-cli download OpenVINO/whisper-large-v3-turbo-int8-ov --local-dir data/models/whisper-large-v3-turbo-int8-ov`.
  A model converted here with `optimum-cli export openvino` (optimum-intel 2.3, transformers 5.15) decoded only "!!!!".
- **Settings (environment):**
  - `STT_ENGINE=openvino` (the image's default): OpenVINO; `torch`: PyTorch.
  - `STT_OV_DEVICE=GPU` or `CPU` (default `CPU`).
  - `STT_OV_MODEL`: the model's folder (default `data/models/whisper-large-v3-turbo-int8-ov`).
- **The GPU under WSL2:** the container needs `--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib`.
- **When it cannot load** (no OpenVINO in the image, no model, no device): the log says why and PyTorch serves.
- **What differs from PyTorch** (`ov_whisper.py`): no token probabilities, so the live path's first-token check on short
  segments is not made (the RMS gate and the blocklist are); a clip with no language given is detected among `languages`
  piece by piece, and the language chosen is not reported. Releasing the GPU unloads the pipeline when it runs on the
  GPU (compiled again on the next request, ~5 s); on the CPU there is nothing to release.

Measured on a Core Ultra 7 268V (Arc 140V, WSL2), two 11.8 s Portuguese clips, the same text as PyTorch:

| Engine | Device | Language given | Language detected |
|---|---|---|---|
| PyTorch fp32 | CPU | 7.4-8.9 s | 14.6-15.1 s |
| OpenVINO int8 | CPU | 3.8-4.4 s | 3.8-4.2 s |
| OpenVINO int8 | Arc 140V | 0.41 s | 0.43 s |

`tests/engine_check.py` checks either engine against a running server.
