"""Markdown table "Mac mini M4 Pro vs board" for the same clips, from a board run and per_clip.csv.

    python3 bench/arm/mac_vs_board.py results/arm/<run-dir>

Speed is seconds of work per minute of audio, summed over the clips the model supports. On the
board it is recognition time without model load (median of the repetitions); on the Mac it is the
dialogue bench's `elapsed_s`. WER is one ratio over both clips: sum of word errors / sum of
reference words, rounded once.
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from pathlib import Path

PER_CLIP = Path("results/dialogues_2027/per_clip.csv")
# Board model id -> (dialogue bench engine id, display name)
MODELS = {
    "tiny": ("whispercpp-tiny", "Whisper tiny (whisper.cpp)"),
    "base": ("whispercpp-base", "Whisper base (whisper.cpp)"),
    "small": ("whispercpp-small", "Whisper small (whisper.cpp)"),
    "large-v3-turbo-q5_0": ("whispercpp-large-v3-turbo-q5", "Whisper large-v3-turbo q5_0 (whisper.cpp)"),
    "moonshine-tiny": ("moonshine-tiny", "Moonshine tiny (EN only)"),
    "moonshine-base": ("moonshine-base", "Moonshine base (EN only)"),
    "vosk-small": ("vosk-small", "Vosk small"),
    "gigaam-v2-ctc": ("gigaam-v2-ctc", "GigaAM v2 CTC (RU only)"),
    "gigaam-v2-rnnt": ("gigaam-v2-rnnt", "GigaAM v2 RNN-T (RU only)"),
    "gigaam-v4-ctc": ("gigaam-v4-ctc", "GigaAM v4 CTC"),
    "gigaam-v4-rnnt": ("gigaam-v4-rnnt", "GigaAM v4 RNN-T"),
}


def board_rows(run_dir: Path) -> dict[str, dict]:
    """Per model: speed (s per min), worst peak RSS, pooled WER, clips — over the board's runs."""
    runs = [json.loads(line) for line in (run_dir / "runs.jsonl").read_text(encoding="utf-8").splitlines()]
    by_clip: dict[tuple[str, str], list[dict]] = {}
    for run in runs:
        by_clip.setdefault((run["model"], run["clip"]), []).append(run)
    out: dict[str, dict] = {}
    for (model, clip), reps in by_clip.items():
        row = out.setdefault(model, {"work_s": 0.0, "audio_s": 0.0, "errors": 0, "words": 0, "rss": 0.0, "clips": []})
        row["work_s"] += statistics.median(r["recognize_s"] for r in reps)
        row["audio_s"] += reps[0]["audio_s"]
        row["errors"] += reps[0]["word_errors"]
        row["words"] += reps[0]["ref_words"]
        row["rss"] = max(row["rss"], *(r["peak_rss_mib"] for r in reps))
        row["clips"].append(clip)
    return out


def mac_row(engine: str, clips: list[str]) -> dict:
    rows = [r for r in csv.DictReader(PER_CLIP.open(encoding="utf-8")) if r["engine"] == engine and r["sample"] in clips]
    return {"work_s": sum(float(r["elapsed_s"]) for r in rows), "audio_s": sum(float(r["duration_s"]) for r in rows),
            "errors": sum(int(r["word_errors"]) for r in rows), "words": sum(int(r["ref_words"]) for r in rows)}


def main() -> None:
    board = board_rows(Path(sys.argv[1]))
    print("| Model | Mac mini M4 Pro, s per min of audio | Raspberry Pi 4, s per min of audio | Pi 4 peak RSS, MiB "
          "| WER Mac | WER Pi 4 |")
    print("|---|---|---|---|---|---|")
    for model, (engine, name) in MODELS.items():
        if model not in board:
            continue
        pi, mac = board[model], mac_row(engine, board[model]["clips"])
        print(f"| {name} | {mac['work_s'] / mac['audio_s'] * 60:.1f} | {pi['work_s'] / pi['audio_s'] * 60:.1f} "
              f"| {pi['rss']:.0f} | {mac['errors'] / mac['words'] * 100:.1f}% | {pi['errors'] / pi['words'] * 100:.1f}% |")


if __name__ == "__main__":
    main()
