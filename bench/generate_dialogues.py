"""Render the two-speaker synthetic dialogue set with ElevenLabs TTS.

Each turn is rendered on its own and the takes are joined with fixed pauses, so
the reference transcript and the speaker timeline (RTTM) are exact by
construction rather than aligned after the fact.

    ELEVENLABS_API_KEY=... python bench/generate_dialogues.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import httpx

TTS_URL = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}"
SAMPLE_RATE = 24000
# Pauses between turns cycle through these values: varied enough to stop a
# diarizer from keying on a fixed gap, deterministic so reruns are identical.
GAPS_S = [0.45, 0.30, 0.60, 0.35, 0.50]
LEAD_IN_S = 0.4


def render_turn(text: str, voice_id: str, model_id: str, out: Path) -> None:
    response = httpx.post(
        TTS_URL.format(voice_id=voice_id),
        params={"output_format": "pcm_24000"},
        headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"]},
        json={"text": text, "model_id": model_id, "voice_settings": {"stability": 0.5}},
        timeout=300,
    )
    response.raise_for_status()
    out.write_bytes(response.content)


def pcm_duration_s(path: Path) -> float:
    return path.stat().st_size / 2 / SAMPLE_RATE


def silence(seconds: float) -> bytes:
    return b"\x00\x00" * int(round(seconds * SAMPLE_RATE))


def build_dialogue(dialogue: dict, model_id: str, out_dir: Path, work: Path) -> dict:
    pcm = bytearray(silence(LEAD_IN_S))
    cursor = LEAD_IN_S
    segments = []
    for index, (speaker, text) in enumerate(dialogue["turns"]):
        voice_id = dialogue["speakers"][speaker]["voice_id"]
        take = work / f"{dialogue['id']}-{index:02d}.pcm"
        if not take.exists():
            render_turn(text, voice_id, model_id, take)
        duration = pcm_duration_s(take)
        segments.append({"speaker": speaker, "start": round(cursor, 3), "end": round(cursor + duration, 3), "text": text})
        pcm += take.read_bytes()
        cursor += duration
        gap = GAPS_S[index % len(GAPS_S)]
        pcm += silence(gap)
        cursor += gap

    raw = work / f"{dialogue['id']}.pcm"
    raw.write_bytes(bytes(pcm))
    mp3 = out_dir / f"{dialogue['id']}.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE), "-ac", "1",
         "-i", str(raw), "-b:a", "128k", str(mp3)],
        check=True,
    )
    return {"segments": segments, "duration_s": round(cursor, 3), "path": mp3}


def write_rttm(path: Path, file_id: str, segments: list[dict]) -> None:
    lines = [
        f"SPEAKER {file_id} 1 {s['start']:.3f} {s['end'] - s['start']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>"
        for s in segments
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scripts", type=Path, default=Path("samples/dialogues/scripts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("samples/dialogues/synthetic"))
    parser.add_argument("--manifest", type=Path, default=Path("samples/manifest_dialogues_synthetic.json"))
    args = parser.parse_args()

    spec = json.loads(args.scripts.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        for dialogue in spec["dialogues"]:
            built = build_dialogue(dialogue, spec["tts_model"], args.out_dir, Path(tmp))
            rttm = args.out_dir / f"{dialogue['id']}.rttm"
            write_rttm(rttm, dialogue["id"], built["segments"])
            samples.append({
                "id": dialogue["id"],
                "language": dialogue["language"],
                "path": str(built["path"]),
                "rttm": str(rttm),
                "num_speakers": len(dialogue["speakers"]),
                "text": " ".join(s["text"] for s in built["segments"]),
                "segments": built["segments"],
                "speakers": dialogue["speakers"],
                "duration_s": built["duration_s"],
            })
            print(f"{dialogue['id']}: {built['duration_s']:.1f}s, {len(built['segments'])} turns")

    manifest = {
        "audio_set_id": "elevenlabs_dialogues_2027",
        "notes": "Synthetic two-speaker dialogues, one ElevenLabs TTS take per turn, joined with fixed pauses. Reference text and speaker timeline are exact by construction. ElevenLabs Scribe listens to its own vendor's TTS here: see docs/methodology.md on vendor self-bias.",
        "sample_defaults": {"synthetic": True, "tts_provider": "elevenlabs", "tts_model": spec["tts_model"]},
        "samples": samples,
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
