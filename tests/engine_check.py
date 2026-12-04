"""Either engine (STT_ENGINE torch or openvino, ov_whisper.py) against the running stt_server: what Cortex and the other
apps ask of it, each answer checked. Run it after any change to the engines, on both images.

  docker run --rm --network <stt_server's network> -v "$PWD/tests:/t:ro" -v <a 16 kHz mono wav of speech>:/clip.wav:ro \
      --entrypoint python cortex:0.2 /t/engine_check.py [http://stt_server:2700] [expected words, comma-separated]

(any image with python-socketio[asyncio_client]). Checks: `transcribe` with the language given (text, its time), detected
among ["en", "pt"] (the same text), with words (each [text, start, end], in order, within the clip), with a prompt (an
answer), a silent clip rejected as silence; a live session of an opt-in sender (`audio_data` with a language, then
`audio_end`): its segments' text and words; the legacy live path (no language): a transcription. Prints the engine
`transcribe` reports through /admin/state when SPEECH_ADMIN_SECRET is set.
"""
import asyncio, os, sys, time, wave

import socketio

URL = sys.argv[1] if len(sys.argv) > 1 else "http://stt_server:2700"
EXPECT = [w.strip().lower() for w in (sys.argv[2] if len(sys.argv) > 2 else "").split(",") if w.strip()]
failures = []


def check(ok, what, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {what}" + (f": {detail}" if detail != "" else ""), flush=True)
    if not ok:
        failures.append(what)


w = wave.open("/clip.wav")
assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2, "a 16 kHz mono PCM16 wav"
pcm16 = w.readframes(w.getnframes())
seconds = len(pcm16) / 32000


def has_expected(text: str) -> bool:
    t = (text or "").lower()
    return all(e in t for e in EXPECT)


async def main():
    if os.environ.get("SPEECH_ADMIN_SECRET"):
        import httpx
        r = httpx.get(f"{URL}/admin/state", headers={"X-Admin-Secret": os.environ["SPEECH_ADMIN_SECRET"]}, timeout=10)
        print("state:", r.json(), flush=True)
    c = socketio.AsyncClient(reconnection=False)
    got: list = []
    c.on("transcription", lambda m: got.append(m))
    await c.connect(URL, transports=["websocket"], wait_timeout=10)

    t = time.time()
    a = await c.call("transcribe", {"audio": pcm16, "language": "pt", "words": False}, timeout=180)
    given = (a or {}).get("text", "")
    check(bool(given) and not a.get("rejected") and has_expected(given), "transcribe, language given",
          f"{time.time() - t:.2f}s for {seconds:.1f}s: {given[:120]!r}")

    t = time.time()
    a = await c.call("transcribe", {"audio": pcm16, "language": None, "languages": ["en", "pt"], "words": False}, timeout=180)
    detected = (a or {}).get("text", "")
    check(detected == given or (has_expected(detected) and bool(detected)), "transcribe, detected among en/pt",
          f"{time.time() - t:.2f}s: {detected[:120]!r}")

    a = await c.call("transcribe", {"audio": pcm16, "language": "pt", "words": True}, timeout=180)
    words = [x for s in (a or {}).get("segments", []) for x in s.get("words", [])]
    ordered = all(words[i][1] <= words[i + 1][1] for i in range(len(words) - 1))
    inside = all(0 <= x[1] <= x[2] <= seconds + 0.5 for x in words)
    check(len(words) >= 5 and ordered and inside, "transcribe, words",
          f"{len(words)} words, first {words[:3]}")

    a = await c.call("transcribe", {"audio": pcm16, "language": "pt", "words": False, "prompt": "Banco CTT"}, timeout=180)
    check(bool((a or {}).get("text")), "transcribe, with a prompt", repr((a or {}).get("text", "")[:120]))

    a = await c.call("transcribe", {"audio": b"\x00\x00" * 16000, "language": "pt", "words": False}, timeout=60)
    check((a or {}).get("rejected") == "silence", "a silent clip rejected as silence", a)

    # a live session of an opt-in sender: the clip in 100 ms packets, then audio_end
    got.clear()
    cid = f"engine-check-{int(time.time())}"
    step = 3200
    for i in range(0, len(pcm16), step):
        await c.emit("audio_data", {"audioData": pcm16[i:i + step], "clientId": cid, "language": "pt"})
        await asyncio.sleep(0.1)                     # at the pace of a microphone (100 ms packets)
    t = time.time()
    end = await c.call("audio_end", {"clientId": cid}, timeout=600)     # PyTorch on a CPU: tens of seconds
    end = f"{end}, audio_end answered in {time.time() - t:.1f}s"
    await asyncio.sleep(1)
    live = " ".join(m.get("text", "") for m in got if m.get("client_id") == cid and m.get("text"))
    live_words = [x for m in got for x in (m.get("words") or [])]
    check(bool(live) and has_expected(live) and len(live_words) >= 5, "live session (language given), segments and words",
          f"{end}; {len(live_words)} words: {live[:120]!r}")

    # the legacy live path (no language: the other apps' microphones)
    got.clear()
    cid = f"engine-check-legacy-{int(time.time())}"
    for i in range(0, len(pcm16), step):
        await c.emit("audio_data", {"audioData": pcm16[i:i + step], "clientId": cid})
        await asyncio.sleep(0.1)                     # at the pace of a microphone (100 ms packets)
    await c.call("audio_end", {"clientId": cid}, timeout=600)
    await asyncio.sleep(1)
    legacy = " ".join(m.get("text", "") for m in got if m.get("client_id") == cid and m.get("text"))
    check(bool(legacy), "live session (legacy, no language)", repr(legacy[:120]))

    await c.disconnect()
    print("FAILED: " + ", ".join(failures) if failures else "all passed", flush=True)
    sys.exit(1 if failures else 0)


asyncio.run(main())
