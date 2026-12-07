"""Score a whisper.cpp run on an ARM64 board: load time, recognition time, RTF, peak RSS (MiB), WER.

    python3 bench/arm/score_run.py clips --manifest M --ids ID [ID ...]   # "id lang mp3" per line
    python3 bench/arm/score_run.py score --manifest M --run-dir DIR       # runs.jsonl + summary.csv

Stdlib only, so it runs on a bare Raspberry Pi OS / Ubuntu image. WER is computed with the same
normalisation as `bench/dialogue_bench.py`, so the board numbers sit next to the Mac ones.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import wave
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))
from text_norm import align_number_forms, normalize  # noqa: E402
from wer_eval import compute_wer  # noqa: E402

WHISPER_MS = re.compile(r"whisper_print_timings:\s+(load|total) time\s*=\s*([\d.]+)\s*ms")
SYSTEM_INFO = re.compile(r"^system_info:.*$", re.MULTILINE)
MAX_RSS = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")
WALL = re.compile(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\):\s*([\d:.]+)")
EXIT = re.compile(r"Exit status:\s*(\d+)")


class RunError(ValueError):
    """A run directory lacks a number we must report; never scored as zero."""


def parse_whisper_timings(log: str) -> dict[str, float]:
    """Model load and total time from whisper.cpp's own timer; recognition is the difference."""
    found = {kind: float(ms) for kind, ms in WHISPER_MS.findall(log)}
    if set(found) != {"load", "total"}:
        raise RunError(f"whisper_print_timings incomplete: {sorted(found)}")
    return {"load_s": found["load"] / 1000, "recognize_s": (found["total"] - found["load"]) / 1000}


def parse_system_info(log: str) -> str:
    match = SYSTEM_INFO.search(log)
    return match.group(0).strip() if match else ""


def wall_seconds(clock: str) -> float:
    seconds = 0.0
    for part in clock.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def parse_gnu_time(report: str) -> dict[str, float | int]:
    """Peak RSS and wall time from `/usr/bin/time -v`; busybox `time` lacks these lines."""
    rss, wall, status = MAX_RSS.search(report), WALL.search(report), EXIT.search(report)
    if not (rss and wall):
        raise RunError("not a GNU `time -v` report (need GNU time, not busybox)")
    return {"peak_rss_mib": round(int(rss.group(1)) / 1024, 1), "wall_s": wall_seconds(wall.group(1)),
            "exit_status": int(status.group(1)) if status else 0}


def transcript_text(stdout: str) -> str:
    """Same join as the bench's whisper_cpp engine: non-empty lines, one space."""
    return " ".join(line.strip() for line in stdout.splitlines() if line.strip())


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(errors, reference words) after the bench's normalisation and number-form alignment."""
    hyp = normalize(hypothesis)
    ref = align_number_forms(normalize(reference), hyp)
    ref_words = len(ref.split())
    return round(compute_wer(ref, hyp) * ref_words), ref_words


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as audio:
        return audio.getnframes() / audio.getframerate()


def load_manifest(path: Path) -> dict[str, dict]:
    return {s["id"]: s for s in json.loads(path.read_text(encoding="utf-8"))["samples"]}


def score_run_dir(run: Path, sample: dict) -> dict:
    """One (model, clip, repetition) directory written by run_whispercpp.sh."""
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    timing = parse_gnu_time((run / "time.txt").read_text(encoding="utf-8"))
    if timing["exit_status"] != 0:
        raise RunError(f"{run.name}: engine exited {timing['exit_status']}")
    # whisper-cli runs time themselves in whisper.log; Python engines (py_engine.py) in timings.json.
    if (run / "timings.json").exists():
        log, whisper = "", json.loads((run / "timings.json").read_text(encoding="utf-8"))
    else:
        log = (run / "whisper.log").read_text(encoding="utf-8", errors="replace")
        whisper = parse_whisper_timings(log)
    audio_s = wav_seconds(Path(meta["wav"]))
    hypothesis = transcript_text((run / "transcript.txt").read_text(encoding="utf-8"))
    errors, ref_words = word_errors(sample["text"], hypothesis)
    return {
        **{k: meta[k] for k in ("model", "clip", "language", "repetition", "threads")},
        "audio_s": round(audio_s, 2), "load_s": round(whisper["load_s"], 3),
        "recognize_s": round(whisper["recognize_s"], 3), "rtf": round(whisper["recognize_s"] / audio_s, 4),
        "wall_s": timing["wall_s"], "peak_rss_mib": timing["peak_rss_mib"],
        "ref_words": ref_words, "word_errors": errors, "wer_pct": round(errors / ref_words * 100, 2),
        "temp_start_c": meta.get("temp_start_c"), "temp_end_c": meta.get("temp_end_c"),
        "system_info": parse_system_info(log), "hypothesis": hypothesis,
    }


def summarize(rows: list[dict]) -> list[dict]:
    """Median over repetitions per (model, clip); WER is deterministic, timings are not."""
    groups: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        groups.setdefault((row["model"], row["clip"]), []).append(row)
    summary = []
    for (model, clip), items in sorted(groups.items()):
        median = {k: round(statistics.median(r[k] for r in items), 3)
                  for k in ("load_s", "recognize_s", "rtf", "wall_s", "peak_rss_mib")}
        # Headroom against a memory limit is set by the worst repetition, not the median.
        median["peak_rss_mib_max"] = max(r["peak_rss_mib"] for r in items)
        summary.append({"model": model, "clip": clip, "language": items[0]["language"],
                        "threads": items[0]["threads"], "runs": len(items), **median,
                        "rtf_min": min(r["rtf"] for r in items), "rtf_max": max(r["rtf"] for r in items),
                        "wer_pct": items[0]["wer_pct"],
                        "wer_varies": len({r["wer_pct"] for r in items}) > 1})
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cmd_clips(args: argparse.Namespace) -> None:
    samples = load_manifest(args.manifest)
    for clip_id in args.ids:
        sample = samples[clip_id]
        print(clip_id, sample["language"], sample["path"])


def cmd_score(args: argparse.Namespace) -> None:
    samples = load_manifest(args.manifest)
    run_dirs = sorted(p.parent for p in args.run_dir.glob("runs/*/meta.json"))
    if not run_dirs:
        raise SystemExit(f"no runs under {args.run_dir}/runs")
    rows = [score_run_dir(run, samples[json.loads((run / "meta.json").read_text())["clip"]]) for run in run_dirs]
    with (args.run_dir / "runs.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    summary = summarize(rows)
    write_csv(args.run_dir / "summary.csv", summary)
    for line in summary:
        print(f"{line['model']:28} {line['clip']:30} load {line['load_s']:6.2f}s  recog {line['recognize_s']:7.2f}s  "
              f"RTF {line['rtf']:.3f}  RSS {line['peak_rss_mib']:7.1f} MiB (max {line['peak_rss_mib_max']:.1f})  WER {line['wer_pct']:6.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    clips = sub.add_parser("clips")
    clips.add_argument("--manifest", type=Path, required=True)
    clips.add_argument("--ids", nargs="+", required=True)
    clips.set_defaults(func=cmd_clips)
    score = sub.add_parser("score")
    score.add_argument("--manifest", type=Path, required=True)
    score.add_argument("--run-dir", type=Path, required=True)
    score.set_defaults(func=cmd_score)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
