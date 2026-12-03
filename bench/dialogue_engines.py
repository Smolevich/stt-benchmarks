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
import time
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


def build(engine_id: str) -> tuple[Engine, Callable[[str, str], Transcript]]:
    engine, factory = ENGINES[engine_id]
    if engine.requires_env and not os.environ.get(engine.requires_env):
        raise RuntimeError(f"{engine.id} requires ${engine.requires_env}")
    return engine, factory(engine.model)
