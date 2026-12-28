"""STT engines for the 2027 dialogue bench: text plus, where the API offers it, speaker-labelled words.

Every engine is a callable `(path, language) -> Transcript`. Cloud engines read their key from
the environment; local ones import their framework lazily so a run only needs the deps of the
engines it actually uses.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

ELEVENLABS_URL = "https://api.elevenlabs.io/v1/speech-to-text"
ASSEMBLYAI_URL = "https://api.assemblyai.com/v2"
DEEPGRAM_URL = "https://api.deepgram.com/v1/listen"
GROQ_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
FISH_AUDIO_URL = "https://api.fish.audio/v1/asr"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Weights of the small on-device models live here, outside the shared Hugging Face cache.
MODELS_DIR = Path(".cache/models")
TINYASR_CLI = Path(".cache/tinyasr-cli")
SAMPLE_RATE = 16000
MOONSHINE_MAX_S = 20.0
GIGAAM_MAX_S = 20.0


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    speaker: str


@dataclass
class Transcript:
    text: str
    words: list[Word] = field(default_factory=list)
    diarized: bool = False


@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    vendor: str
    kind: str  # "cloud" | "local" | "llm"
    model: str
    diarization: bool
    usd_per_hour: float | None
    price_note: str
    requires_env: str = ""
    languages: tuple[str, ...] = ("ru", "en")


def _mime(path: str) -> str:
    return mimetypes.guess_type(path)[0] or "application/octet-stream"


def elevenlabs(model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        with open(path, "rb") as audio:
            response = httpx.post(
                ELEVENLABS_URL,
                headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
                files={"file": (Path(path).name, audio, _mime(path))},
                data={"model_id": model, "language_code": language, "diarize": "true",
                      "tag_audio_events": "false"},
                timeout=600,
            )
        response.raise_for_status()
        payload = response.json()
        words = [
            Word(w["text"], float(w["start"]), float(w["end"]), str(w.get("speaker_id")))
            for w in payload.get("words", [])
            if w.get("type") == "word"
        ]
        return Transcript(payload.get("text", "").strip(), words, diarized=True)

    return run


def assemblyai(model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        headers = {"Authorization": os.environ["ASSEMBLYAI_API_KEY"]}
        upload = httpx.post(f"{ASSEMBLYAI_URL}/upload", headers=headers,
                            content=Path(path).read_bytes(), timeout=600)
        upload.raise_for_status()
        job = httpx.post(
            f"{ASSEMBLYAI_URL}/transcript",
            headers=headers,
            json={"audio_url": upload.json()["upload_url"], "speech_models": [model],
                  "language_code": language, "language_detection": False,
                  "speaker_labels": True, "punctuate": True, "format_text": True},
            timeout=60,
        )
        job.raise_for_status()
        job_id = job.json()["id"]
        while True:
            status = httpx.get(f"{ASSEMBLYAI_URL}/transcript/{job_id}", headers=headers, timeout=60)
            status.raise_for_status()
            payload = status.json()
            if payload["status"] == "completed":
                break
            if payload["status"] == "error":
                raise RuntimeError(payload.get("error", "assemblyai error"))
            time.sleep(0.5)
        words = [
            Word(w["text"], w["start"] / 1000, w["end"] / 1000, str(w.get("speaker")))
            for w in payload.get("words") or []
        ]
        return Transcript((payload.get("text") or "").strip(), words, diarized=True)

    return run


def deepgram(model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        response = httpx.post(
            DEEPGRAM_URL,
            params={"model": model, "language": language, "smart_format": "true",
                    "punctuate": "true", "diarize": "true"},
            headers={"Authorization": f"Token {os.environ['DEEPGRAM_API_KEY']}",
                     "Content-Type": _mime(path)},
            content=Path(path).read_bytes(),
            timeout=600,
        )
        response.raise_for_status()
        alternative = response.json()["results"]["channels"][0]["alternatives"][0]
        words = [
            Word(w.get("punctuated_word", w["word"]), float(w["start"]), float(w["end"]), str(w.get("speaker")))
            for w in alternative.get("words", [])
        ]
        return Transcript(alternative.get("transcript", "").strip(), words, diarized=True)

    return run


def groq(model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        with open(path, "rb") as audio:
            response = httpx.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                files={"file": (Path(path).name, audio, _mime(path))},
                data={"model": model, "language": language, "temperature": "0", "response_format": "json"},
                timeout=600,
            )
        response.raise_for_status()
        return Transcript(response.json().get("text", "").strip())

    return run


def fish_audio(_model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        with open(path, "rb") as audio:
            response = httpx.post(
                FISH_AUDIO_URL,
                headers={"Authorization": f"Bearer {os.environ['FISH_AUDIO_API_KEY']}"},
                files={"audio": (Path(path).name, audio, _mime(path))},
                data={"language": language, "ignore_timestamps": "true"},
                timeout=600,
            )
        response.raise_for_status()
        return Transcript(response.json().get("text", "").strip())

    return run


LLM_PROMPT = (
    "Transcribe this {language} audio verbatim, in the original language and script. "
    "There may be several speakers. Return ONLY a JSON array, one item per speaker turn: "
    '[{{"speaker": "S1", "start": 0.0, "end": 3.2, "text": "..."}}]. '
    "start/end are seconds from the beginning of the file. Do not translate, summarise or add notes."
)
LANGUAGE_NAMES = {"ru": "Russian", "en": "English"}


def parse_llm_turns(content: str) -> list[dict]:
    """Pull the JSON array out of an LLM reply, tolerating code fences and chatter around it."""
    match = re.search(r"\[.*\]", content, re.DOTALL)
    if not match:
        return []
    try:
        turns = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    return [t for t in turns if isinstance(t, dict) and str(t.get("text", "")).strip()]


def turns_to_transcript(turns: list[dict]) -> Transcript:
    """Spread each turn's span evenly over its words so DER can be scored the same way as for word-level APIs."""
    words: list[Word] = []
    for turn in turns:
        tokens = str(turn["text"]).split()
        try:
            start, end = float(turn["start"]), float(turn["end"])
        except (KeyError, TypeError, ValueError):
            start = end = 0.0
        step = (end - start) / len(tokens) if tokens and end > start else 0.0
        for index, token in enumerate(tokens):
            words.append(Word(token, start + index * step, start + (index + 1) * step, str(turn.get("speaker"))))
    text = " ".join(str(t["text"]).strip() for t in turns)
    return Transcript(text, words, diarized=bool(words))


def openrouter_audio(model: str) -> Callable[[str, str], Transcript]:
    def run(path: str, language: str) -> Transcript:
        audio_b64 = base64.b64encode(Path(path).read_bytes()).decode()
        response = httpx.post(
            OPENROUTER_URL,
            headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
            json={
                "model": model,
                "temperature": 0,
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": LLM_PROMPT.format(language=LANGUAGE_NAMES.get(language, language))},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": Path(path).suffix.lstrip(".")}},
                ]}],
            },
            timeout=600,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"] or ""
        turns = parse_llm_turns(content)
        if not turns and content.strip():
            # The model ignored the requested format and answered in prose. Its words still
            # count for WER; as diarization it is one speaker with no timing, scored as such.
            turns = [{"speaker": "S1", "start": 0.0, "end": 0.0, "text": content.strip()}]
        return turns_to_transcript(turns)

    return run


def mlx_whisper(model: str) -> Callable[[str, str], Transcript]:
    import mlx_whisper as mw

    def run(path: str, language: str) -> Transcript:
        result = mw.transcribe(path, path_or_hf_repo=model, language=language)
        return Transcript(str(result.get("text", "")).strip())

    return run


def parakeet_mlx(model: str) -> Callable[[str, str], Transcript]:
    from parakeet_mlx import from_pretrained

    loaded = from_pretrained(model)

    def run(path: str, language: str) -> Transcript:
        result = loaded.transcribe(path, chunk_duration=120.0, overlap_duration=15.0)
        return Transcript(str(result.text).strip())

    return run


def pcm16k(path: str) -> bytes:
    """Mono 16 kHz signed 16-bit PCM, the input every small on-device model expects."""
    return subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(SAMPLE_RATE), "-"],
                          capture_output=True, check=True).stdout


def whisper_cpp(model: str) -> Callable[[str, str], Transcript]:
    """-mc 0: no previous-window text as prompt. With it whisper.cpp jumps past whole windows on
    dialogue (turbo kept 153 of 216 words of a Russian scene, 32 % WER against 5 % without)."""
    weights = MODELS_DIR / "whispercpp" / model

    def run(path: str, language: str) -> Transcript:
        out = subprocess.run(["whisper-cli", "-m", str(weights), "-l", language, "-nt", "-np", "-mc", "0", "-f", path],
                             capture_output=True, text=True, check=True).stdout
        return Transcript(" ".join(line.strip() for line in out.splitlines() if line.strip()))

    return run


def tinyasr_text(stdout: str) -> str:
    """Text from the JSON line the CLI prints per file; anything else raises instead of scoring as silence."""
    reply = json.loads(stdout)
    if reply.get("error"):
        raise ValueError(f"tinyasr-cli: {reply['error']}")
    text = reply.get("text")
    if not isinstance(text, str):
        raise ValueError(f"tinyasr-cli: text is {type(text).__name__}, not a string")
    return text.strip()


def tinyasr(model: str) -> Callable[[str, str], Transcript]:
    """TinyASR is GPL-3.0, so it stays an external program: TINYASR_CLI is a thin wrapper around the
    library's whole-file pass, `<model> <vad> <lang> <beam> <threads> <vocab|-> <16 kHz mono wav>`.
    How to build one: docs/dialogues-2027.md."""
    weights = MODELS_DIR / "tinyasr"

    def run(path: str, language: str) -> Transcript:
        with tempfile.TemporaryDirectory() as tmp:
            wav = f"{tmp}/audio.wav"
            with wave.open(wav, "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(SAMPLE_RATE)
                out.writeframes(pcm16k(path))
            # Beam 4 is the library default; 4 threads is what its published Apple Silicon speed uses.
            stdout = subprocess.run([str(TINYASR_CLI), str(weights / model), str(weights / "silero_vad.onnx"),
                                     language, "4", "4", "-", wav],
                                    capture_output=True, text=True, check=True).stdout
        return Transcript(tinyasr_text(stdout))

    return run


def vosk_model_name(model: str, language: str) -> str:
    return model.format(lang="ru-0.22" if language == "ru" else "en-us-0.15")


def vosk_transcribe(loaded, path: str) -> str:
    """Kaldi recognizer over 0.25 s PCM blocks; shared with the ARM board runner."""
    from vosk import KaldiRecognizer

    recognizer = KaldiRecognizer(loaded, SAMPLE_RATE)
    pcm, parts = pcm16k(path), []
    for k in range(0, len(pcm), 8000):
        if recognizer.AcceptWaveform(pcm[k:k + 8000]):
            parts.append(json.loads(recognizer.Result())["text"])
    parts.append(json.loads(recognizer.FinalResult())["text"])
    return " ".join(p for p in parts if p)


def vosk_small(model: str) -> Callable[[str, str], Transcript]:
    from vosk import Model, SetLogLevel

    SetLogLevel(-1)
    models: dict[str, Model] = {}

    def run(path: str, language: str) -> Transcript:
        if language not in models:
            models[language] = Model(str(MODELS_DIR / "vosk" / vosk_model_name(model, language)))
        return Transcript(vosk_transcribe(models[language], path))

    return run


def quiet_cuts(samples, max_s: float) -> list[int]:
    """Cut points no further apart than max_s, each at the quietest 0.1 s in the last third of
    the window, so a chunk boundary lands in a pause rather than inside a word."""
    import numpy as np

    frame, cuts, start = SAMPLE_RATE // 10, [0], 0
    limit = int(max_s * SAMPLE_RATE)
    while len(samples) - start > limit:
        lo, hi = start + limit * 2 // 3, start + limit
        energy = [float(np.abs(samples[k:k + frame]).mean()) for k in range(lo, hi - frame, frame)]
        start = lo + frame * int(np.argmin(energy)) + frame // 2
        cuts.append(start)
    return cuts + [len(samples)]


def moonshine(model: str) -> Callable[[str, str], Transcript]:
    """Moonshine is trained on short utterances: long files go in pause-cut chunks."""
    import numpy as np
    from moonshine_onnx import MoonshineOnnxModel, load_tokenizer

    loaded, tokenizer = MoonshineOnnxModel(model_name=model), load_tokenizer()

    def run(path: str, language: str) -> Transcript:
        samples = np.frombuffer(pcm16k(path), dtype=np.int16).astype(np.float32) / 32768.0
        cuts = quiet_cuts(samples, MOONSHINE_MAX_S)
        texts = [tokenizer.decode_batch(loaded.generate(samples[a:b][None, :]))[0] for a, b in zip(cuts, cuts[1:])]
        return Transcript(" ".join(t.strip() for t in texts if t.strip()))

    return run


def gigaam_text(result) -> str:
    """v2 (pip gigaam 0.1) returns a str; v4 (gigaam 1.0) returns {"e2e", "raw"} heads, of which
    e2e is the punctuated text a user sees. Scoring normalises both the same way."""
    if isinstance(result, dict):
        result = result["e2e"]
    return str(getattr(result, "text", result)).strip()


def gigaam(model: str) -> Callable[[str, str], Transcript]:
    """Sber GigaAM: v2 (pip `gigaam` 0.1.0, the 2026 bench's models) and v4 (gigaam 1.0 from
    GitHub). `transcribe` refuses audio over ~25 s and the long-form path needs a VAD the other
    engines don't get, so long files go in the same pause-cut chunks as Moonshine."""
    import numpy as np
    import gigaam as giga

    loaded = giga.load_model(model)

    def run(path: str, language: str) -> Transcript:
        pcm = np.frombuffer(pcm16k(path), dtype=np.int16)
        cuts = quiet_cuts(pcm.astype(np.float32) / 32768.0, GIGAAM_MAX_S)
        texts = []
        with tempfile.TemporaryDirectory() as tmp:
            for n, (a, b) in enumerate(zip(cuts, cuts[1:])):
                chunk = f"{tmp}/{n}.wav"
                with wave.open(chunk, "wb") as out:
                    out.setnchannels(1)
                    out.setsampwidth(2)
                    out.setframerate(SAMPLE_RATE)
                    out.writeframes(pcm[a:b].tobytes())
                texts.append(gigaam_text(loaded.transcribe(chunk)))
        return Transcript(" ".join(t for t in texts if t))

    return run


def cohere_transcribe(model: str) -> Callable[[str, str], Transcript]:
    """Cohere Transcribe 2 (open weights, transformers >= main of Dec 2026). The processor splits
    audio over 35 s at quiet points itself and decode rejoins the chunks via audio_chunk_index.
    Weights download into HF_HUB_CACHE (set it to .cache/hf like Moonshine)."""
    import numpy as np
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(model)
    loaded = AutoModelForSpeechSeq2Seq.from_pretrained(model, dtype=torch.bfloat16).to(device)

    def run(path: str, language: str) -> Transcript:
        audio = np.frombuffer(pcm16k(path), dtype=np.int16).astype(np.float32) / 32768.0
        inputs = processor.apply_transcription_request(audio, language=language).to(device, dtype=loaded.dtype)
        with torch.inference_mode():
            outputs = loaded.generate(**inputs)
        text = processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
        return Transcript(str(text).strip())

    return run


def apple_speech(binary: str) -> Callable[[str, str], Transcript]:
    locales = {"ru": "ru-RU", "en": "en-US"}

    def run(path: str, language: str) -> Transcript:
        out = subprocess.run([binary, locales[language], path], capture_output=True, text=True, check=True).stdout
        return Transcript(out.strip())

    return run


ENGINES: dict[str, tuple[Engine, Callable[[str], Callable[[str, str], Transcript]]]] = {}


def register(engine: Engine, factory: Callable[[str], Callable[[str, str], Transcript]]) -> None:
    ENGINES[engine.id] = (engine, factory)


# Prices are list prices for pre-recorded audio as published on 03.12.2026; LLM rows are
# estimated from token prices (see docs/dialogues-2027.md).
register(Engine("elevenlabs-scribe-v3", "ElevenLabs Scribe v3", "ElevenLabs", "cloud", "scribe_v3", True, 0.20,
                "elevenlabs.io/pricing/api", "ELEVENLABS_API_KEY"), elevenlabs)
register(Engine("elevenlabs-scribe-v2", "ElevenLabs Scribe v2", "ElevenLabs", "cloud", "scribe_v2", True, 0.20,
                "elevenlabs.io/pricing/api", "ELEVENLABS_API_KEY"), elevenlabs)
# Deprecated by ElevenLabs, kept because it is still what many integrations (and our bot's
# accurate mode) call; the row shows what staying on it costs.
register(Engine("elevenlabs-scribe-v1", "ElevenLabs Scribe v1 (deprecated)", "ElevenLabs", "cloud", "scribe_v1", True,
                0.20, "elevenlabs.io/pricing/api", "ELEVENLABS_API_KEY"), elevenlabs)
register(Engine("assemblyai-stt-3.7", "AssemblyAI STT-3.7", "AssemblyAI", "cloud", "assemblyai-stt-3-7", True, 0.21,
                "assemblyai.com/docs models page", "ASSEMBLYAI_API_KEY"), assemblyai)
register(Engine("assemblyai-universal-2", "AssemblyAI Universal-2", "AssemblyAI", "cloud", "universal-2", True, 0.15,
                "assemblyai.com/docs models page", "ASSEMBLYAI_API_KEY"), assemblyai)
register(Engine("deepgram-nova-3", "Deepgram Nova-3", "Deepgram", "cloud", "nova-3", True, 0.46,
                "deepgram.com/pricing, monolingual PAYG", "DEEPGRAM_API_KEY"), deepgram)
register(Engine("deepgram-nova-2", "Deepgram Nova-2", "Deepgram", "cloud", "nova-2", True, 0.26,
                "deepgram.com/pricing, PAYG", "DEEPGRAM_API_KEY"), deepgram)
register(Engine("groq-whisper-large-v3-turbo", "Whisper large-v3-turbo (Groq)", "Groq", "cloud",
                "whisper-large-v3-turbo", False, 0.04, "console.groq.com/docs/speech-to-text", "GROQ_API_KEY"), groq)
register(Engine("groq-whisper-large-v3", "Whisper large-v3 (Groq)", "Groq", "cloud", "whisper-large-v3", False, 0.111,
                "console.groq.com/docs/speech-to-text", "GROQ_API_KEY"), groq)
register(Engine("fish-audio-asr", "Fish Audio transcribe-1", "Fish Audio", "cloud", "transcribe-1", False, 0.36,
                "fish.audio pricing (Aug 2026)", "FISH_AUDIO_API_KEY"), fish_audio)
register(Engine("gemini-3.8-flash", "Gemini 3.8 Flash (prompted)", "Google", "llm", "google/gemini-3.8-flash", True,
                None, "token-priced via OpenRouter", "OPENROUTER_API_KEY"), openrouter_audio)
register(Engine("gemini-4-hydrogen", "Gemini 4 Hydrogen (prompted)", "Google", "llm", "google/gemini-4-hydrogen", True,
                None, "token-priced via OpenRouter", "OPENROUTER_API_KEY"), openrouter_audio)
register(Engine("gemini-4-carbon", "Gemini 4 Carbon (prompted)", "Google", "llm", "google/gemini-4-carbon", True,
                None, "token-priced via OpenRouter", "OPENROUTER_API_KEY"), openrouter_audio)
register(Engine("gpt-audio-mini", "GPT Audio mini (prompted)", "OpenAI", "llm", "openai/gpt-audio-mini", True,
                None, "token-priced via OpenRouter", "OPENROUTER_API_KEY"), openrouter_audio)
register(Engine("voxtral-small", "Voxtral Small 24B (prompted)", "Mistral", "llm", "mistralai/voxtral-small-24b-2507",
                True, None, "token-priced via OpenRouter", "OPENROUTER_API_KEY"), openrouter_audio)
register(Engine("mlx-whisper-large-v3-turbo", "Whisper large-v3-turbo (MLX, local)", "OpenAI weights", "local",
                "mlx-community/whisper-large-v3-turbo", False, 0.0, "local, Mac mini M4 Pro"), mlx_whisper)
register(Engine("parakeet-tdt-0.6b-v3-mlx", "Parakeet TDT 0.6B v3 (MLX, local)", "NVIDIA weights", "local",
                "mlx-community/parakeet-tdt-0.6b-v3", False, 0.0, "local, Mac mini M4 Pro"), parakeet_mlx)

# Small on-device models (phones, speakers): weights in .cache/models, run on the Mac mini CPU/GPU.
for size, file in [("tiny", "ggml-tiny.bin"), ("base", "ggml-base.bin"), ("small", "ggml-small.bin"),
                   ("large-v3-turbo-q5", "ggml-large-v3-turbo-q5_0.bin")]:
    register(Engine(f"whispercpp-{size}", f"Whisper {size} (whisper.cpp, local)", "OpenAI weights", "local", file,
                    False, 0.0, "local, Mac mini M4 Pro"), whisper_cpp)
# TinyASR (github.com/dkaraush/tinyasr, GPL-3.0-or-later): Russian, English, Ukrainian; no diarization.
register(Engine("tinyasr-en-ru-uk", "TinyASR en-ru-uk (INT4, local)", "TinyASR", "local", "en-ru-uk.tzf", False, 0.0,
                "local, Mac mini M4 Pro"), tinyasr)
register(Engine("vosk-small", "Vosk small (local)", "Alpha Cephei", "local", "vosk-model-small-{lang}", False, 0.0,
                "local, Mac mini M4 Pro"), vosk_small)
register(Engine("moonshine-base", "Moonshine base (ONNX, local)", "Useful Sensors", "local", "moonshine/base", False,
                0.0, "local, Mac mini M4 Pro", languages=("en",)), moonshine)
register(Engine("moonshine-tiny", "Moonshine tiny (ONNX, local)", "Useful Sensors", "local", "moonshine/tiny", False,
                0.0, "local, Mac mini M4 Pro", languages=("en",)), moonshine)
# Sber GigaAM v2, the two models of the 2026 bench (pip gigaam 0.1.0). Russian only.
register(Engine("gigaam-v2-ctc", "GigaAM v2 CTC (Sber, local)", "Sber", "local", "v2_ctc", False, 0.0,
                "local, Mac mini M4 Pro", languages=("ru",)), gigaam)
register(Engine("gigaam-v2-rnnt", "GigaAM v2 RNN-T (Sber, local)", "Sber", "local", "v2_rnnt", False, 0.0,
                "local, Mac mini M4 Pro", languages=("ru",)), gigaam)
# GigaAM v4 (Nov 2026) is Russian + English; gigaam 1.0 needs torch >= 2.6, so it has its own venv.
register(Engine("gigaam-v4-ctc", "GigaAM v4 CTC (Sber, local)", "Sber", "local", "v4_ctc", False, 0.0,
                "local, Mac mini M4 Pro"), gigaam)
register(Engine("gigaam-v4-rnnt", "GigaAM v4 RNN-T (Sber, local)", "Sber", "local", "v4_rnnt", False, 0.0,
                "local, Mac mini M4 Pro"), gigaam)
# Cohere Transcribe 2 (07.12.2026, Apache 2.0): 14 languages, no Russian; no diarization.
register(Engine("cohere-transcribe-2", "Cohere Transcribe 2 (2B, local)", "Cohere", "local",
                "CohereLabs/cohere-transcribe-2.0", False, 0.0, "local, Mac mini M4 Pro", languages=("en",)),
         cohere_transcribe)
register(Engine("cohere-transcribe-2-nano", "Cohere Transcribe 2 nano (450M, local)", "Cohere", "local",
                "CohereLabs/cohere-transcribe-2.0-nano", False, 0.0, "local, Mac mini M4 Pro", languages=("en",)),
         cohere_transcribe)
register(Engine("apple-speech", "Apple SpeechAnalyzer (macOS 26, local)", "Apple", "local", ".cache/apple-speech",
                False, 0.0, "local, Mac mini M4 Pro"), apple_speech)


def build(engine_id: str) -> tuple[Engine, Callable[[str, str], Transcript]]:
    engine, factory = ENGINES[engine_id]
    if engine.requires_env and not os.environ.get(engine.requires_env):
        raise RuntimeError(f"{engine.id} requires ${engine.requires_env}")
    return engine, factory(engine.model)
