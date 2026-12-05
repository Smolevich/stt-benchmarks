"""2027 dialogue bench: WER/CER, diarization error rate (DER) and latency on two-speaker+ dialogues.

    python bench/dialogue_bench.py run --engines all          # needs provider keys in env
    python bench/dialogue_bench.py score                       # rescore cached transcripts

Transcripts are cached per (engine, sample) under results/dialogues_2027/raw/, so scoring
changes never cost another API call; `run --force` re-transcribes.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

sys.path.append(str(Path(__file__).resolve().parent))
from dialogue_engines import ENGINES, Transcript, Word, build  # noqa: E402
from wer_eval import compute_cer, compute_wer  # noqa: E402

MANIFESTS = [Path("samples/manifest_dialogues_synthetic.json"), Path("samples/manifest_dialogues_real.json"),
             Path("samples/manifest_dialogues_video.json")]
OUT_DIR = Path("results/dialogues_2027")
# Collar forgives boundary jitter around each reference turn edge; 0.25 s is the common
# choice in diarization papers and keeps the score about who spoke, not where a word ends.
DER_COLLAR_S = 0.25
# Hypothesis words of one speaker closer than this merge into one segment.
MERGE_GAP_S = 0.5
SILENCE_DB = -35
MIN_SILENCE_S = 0.25
# Orthographic variants that are not recognition errors (British/American, ё/е, translit).
SPELLING = {
    "honoured": "honored", "neighbours": "neighbors", "stepanovitch": "stepanovich",
    "vassilevitch": "vasilievich", "vassilievitch": "vasilievich", "vasilyevich": "vasilievich",
    "vassilievich": "vasilievich", "natalya": "natalia", "chubukov": "chubukov", "dr": "doctor",
}


# Numbers are spoken as words in the references, engines write them however they like.
# Formatting is not a recognition error, so a spoken form is swapped for the written form
# the hypothesis actually used (when it used one of these). A wrong number still counts.
NUMBER_FORMS: list[tuple[str, list[str]]] = [
    ("nineteen eighty seven", ["1987"]), ("fourteenth", ["14th", "14"]), ("nine fifteen", ["9 15", "915"]),
    ("half past three", ["3 30", "330"]), ("ten minutes", ["10 minutes"]), ("forty people", ["40 people"]),
    ("forty years", ["40 years"]), ("eighteen thousand dollars", ["18000 dollars", "18000"]),
    ("eleven weeks", ["11 weeks"]), ("three months", ["3 months"]), ("third month", ["3rd month"]),
    ("three hundred years", ["300 years"]), ("doctor", ["dr"]),
    ("one hundred million", ["100 million", "100000000"]),
    ("четыре семь два девять ноль один", ["4 7 2 9 0 1", "472901", "47 29 01", "472 901"]),
    ("сто двенадцать", ["112"]), ("третий подъезд", ["3 подъезд", "3й подъезд", "3 й подъезд"]),
    ("с десяти до двух", ["с 10 до 2", "с 10 до 14", "с 10 00 до 14 00", "с 10 00 до 2"]),
    ("тысяч двадцать", ["тысяч 20", "20 тысяч", "20000"]), ("пять дней", ["5 дней"]),
    ("одиннадцать вечера", ["11 вечера", "23 00"]), ("на троих", ["на 3х", "на 3 х", "на 3"]),
    ("на двоих", ["на 2х", "на 2 х", "на 2"]), ("пару дней", ["2 дня"]),
    ("триста лет", ["300 лет"]), ("триста рублей", ["300 рублей"]), ("пять десятин", ["5 десятин"]),
    ("лет сорок", ["лет 40", "40 лет"]), ("десять минут", ["10 минут"]),
]


def align_number_forms(ref: str, hyp: str) -> str:
    padded_hyp = f" {hyp} "
    for spoken, written in NUMBER_FORMS:
        if f" {spoken} " not in f" {ref} ":
            continue
        for form in written:
            if f" {form} " in padded_hyp:
                ref = f" {ref} ".replace(f" {spoken} ", f" {form} ", 1).strip()
                break
    return ref


# Hesitation sounds: some engines keep them, transcripts and the hearing record drop them.
# Same rule as the Whisper English normalizer, so spontaneous speech is not scored on "uh".
FILLERS = {"um", "uh", "uhm", "hmm", "mm", "mhm", "er", "erm", "ah", "эм", "мм", "ээ"}


def normalize(text: str) -> str:
    text = text.lower().replace("ё", "е").replace("—", " ").replace("–", " ")
    words = re.sub(r"[^\w\s-]", " ", text).replace("-", " ").split()
    return " ".join(SPELLING.get(w, w) for w in words if w not in FILLERS)


REFERENCE_FILES = [Path("samples/dialogues/real/references.json"), Path("samples/dialogues/video/references.json")]


def reference_turns() -> dict[str, list[tuple[str, str]]]:
    clips = [c for f in REFERENCE_FILES for c in json.loads(f.read_text(encoding="utf-8"))["clips"]]
    return {c["id"]: [(speaker, text) for speaker, text in c["turns"]] for c in clips}


def load_samples() -> list[dict]:
    real_turns = reference_turns()
    samples = []
    for manifest in MANIFESTS:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        for sample in data["samples"]:
            turns = ([(seg["speaker"], seg["text"]) for seg in sample["segments"]] if "segments" in sample
                     else real_turns[sample["id"]])
            samples.append({**data.get("sample_defaults", {}), **sample, "set": data["audio_set_id"], "turns": turns})
    return samples


def cache_path(engine_id: str, sample_id: str) -> Path:
    return OUT_DIR / "raw" / engine_id / f"{sample_id}.json"


def run(engine_ids: list[str], samples: list[dict], force: bool) -> None:
    for engine_id in engine_ids:
        try:
            engine, transcribe = build(engine_id)
        except Exception as exc:  # missing key or local dep: skip the engine, keep the run going
            print(f"[skip] {engine_id}: {exc}", file=sys.stderr)
            continue
        for sample in samples:
            if sample["language"] not in engine.languages:
                continue
            target = cache_path(engine_id, sample["id"])
            if target.exists() and not force:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                started = time.monotonic()
                result = transcribe(sample["path"], sample["language"])
                elapsed = time.monotonic() - started
            except Exception as exc:
                print(f"[error] {engine_id} {sample['id']}: {exc}", file=sys.stderr)
                continue
            target.write_text(json.dumps({
                "engine": engine_id, "sample": sample["id"], "elapsed_s": round(elapsed, 3),
                "text": result.text, "diarized": result.diarized,
                "words": [asdict(w) for w in result.words],
            }, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            print(f"[ok] {engine_id} {sample['id']} {elapsed:.1f}s", flush=True)


def read_rttm(path: str) -> Annotation:
    annotation = Annotation()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        start, duration, speaker = float(parts[3]), float(parts[4]), parts[7]
        annotation[Segment(start, start + duration)] = speaker
    return annotation


def speech_regions(path: str, total_s: float) -> list[tuple[float, float]]:
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", path, "-af", f"silencedetect=noise={SILENCE_DB}dB:d={MIN_SILENCE_S}",
         "-f", "null", "-"], capture_output=True, text=True).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    regions, cursor = [], 0.0
    for s, e in zip(starts, ends):
        if s > cursor:
            regions.append((cursor, s))
        cursor = e
    if cursor < total_s:
        regions.append((cursor, total_s))
    return regions


def reference_annotation(sample: dict) -> Annotation:
    """Reference turns clipped to audible regions, so in-turn pauses are not scored as speech."""
    clipped = Annotation()
    regions = speech_regions(sample["path"], sample["duration_s"])
    for segment, _, speaker in read_rttm(sample["rttm"]).itertracks(yield_label=True):
        for start, end in regions:
            lo, hi = max(segment.start, start), min(segment.end, end)
            if hi - lo > 0.05:
                clipped[Segment(lo, hi)] = speaker
    return clipped


def hypothesis_annotation(words: list[Word]) -> Annotation:
    annotation = Annotation()
    current: list[Word] = []
    for word in sorted((w for w in words if w.end > w.start), key=lambda w: w.start):
        if current and (word.speaker != current[-1].speaker or word.start - current[-1].end > MERGE_GAP_S):
            annotation[Segment(current[0].start, current[-1].end)] = current[0].speaker
            current = []
        current.append(word)
    if current:
        annotation[Segment(current[0].start, current[-1].end)] = current[0].speaker
    return annotation


def word_errors(ref: str, hyp: str) -> int:
    ref_len = len(ref.split())
    if ref_len == 0:
        return len(hyp.split())
    return round(compute_wer(ref, hyp) * ref_len)


def cp_wer(turns: list[tuple[str, str]], words: list[Word], full_hyp: str) -> float:
    """Concatenated minimum-permutation WER (CHiME-6 cpWER): every reference speaker's words
    are compared with the words of the hypothesis speaker they map to, under the best
    one-to-one mapping. Needs no timestamps, so it scores LLM 'diarization' fairly too."""
    ref_by_speaker: dict[str, list[str]] = {}
    for speaker, text in turns:
        ref_by_speaker.setdefault(speaker, []).append(text)
    refs = [align_number_forms(normalize(" ".join(parts)), full_hyp) for parts in ref_by_speaker.values()]
    hyp_by_speaker: dict[str, list[str]] = {}
    for word in sorted(words, key=lambda w: w.start):
        hyp_by_speaker.setdefault(word.speaker, []).append(word.text)
    hyps = [normalize(" ".join(parts)) for parts in hyp_by_speaker.values()]
    slots = hyps + [""] * len(refs)
    best = min(
        sum(word_errors(ref, slots[j]) for ref, j in zip(refs, perm))
        + sum(len(h.split()) for j, h in enumerate(hyps) if j not in perm)
        for perm in itertools.permutations(range(len(slots)), len(refs))
    )
    return best / sum(len(r.split()) for r in refs)


def score_sample(sample: dict, cached: dict) -> dict:
    hyp = normalize(cached["text"])
    ref = align_number_forms(normalize(sample["text"]), hyp)
    ref_words = len(ref.split())
    wer = compute_wer(ref, hyp)
    row = {
        "engine": cached["engine"], "sample": sample["id"], "set": sample["set"],
        "language": sample["language"], "synthetic": bool(sample.get("synthetic")),
        # Filmed clips are pooled apart from the read play, or they would move its headline numbers.
        "group": sample.get("group") or ("synthetic" if sample.get("synthetic") else "real"),
        "duration_s": sample["duration_s"], "ref_words": ref_words,
        "word_errors": round(wer * ref_words), "wer_pct": round(wer * 100, 2),
        "cer_pct": round(compute_cer(ref, hyp) * 100, 2),
        "elapsed_s": cached["elapsed_s"],
        "latency_per_10s": round(cached["elapsed_s"] / sample["duration_s"] * 10, 3),
        "ref_speakers": sample["num_speakers"], "hyp_speakers": None,
        "cpwer_pct": None, "der_pct": None, "confusion_pct": None, "missed_pct": None, "false_alarm_pct": None,
    }
    words = [Word(**w) for w in cached["words"]]
    if cached["diarized"] and words:
        metric = DiarizationErrorRate(collar=DER_COLLAR_S, skip_overlap=False)
        reference = reference_annotation(sample)
        hypothesis = hypothesis_annotation(words)
        parts = metric(reference, hypothesis, detailed=True)
        total = parts["total"]
        row.update({
            "hyp_speakers": len({w.speaker for w in words}),
            "cpwer_pct": round(cp_wer(sample["turns"], words, hyp) * 100, 2),
            "der_pct": round(parts["diarization error rate"] * 100, 2),
            "confusion_pct": round(parts["confusion"] / total * 100, 2),
            "missed_pct": round(parts["missed detection"] / total * 100, 2),
            "false_alarm_pct": round(parts["false alarm"] / total * 100, 2),
        })
    return row


def summarize(rows: list[dict]) -> list[dict]:
    """Pool per (engine, set, language): WER = all word errors / all reference words, DER = duration-weighted."""
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        kind = row["group"]
        groups.setdefault((row["engine"], kind, row["language"]), []).append(row)
        groups.setdefault((row["engine"], kind, "all"), []).append(row)
    summary = []
    for (engine_id, kind, language), items in sorted(groups.items()):
        engine = ENGINES[engine_id][0]
        der_items = [r for r in items if r["der_pct"] is not None]
        duration = sum(r["duration_s"] for r in items)
        summary.append({
            "engine": engine_id, "label": engine.label, "vendor": engine.vendor, "kind": engine.kind,
            "data": kind, "language": language, "clips": len(items),
            "wer_pct": round(sum(r["word_errors"] for r in items) / sum(r["ref_words"] for r in items) * 100, 2),
            "cer_pct": round(sum(r["cer_pct"] * r["duration_s"] for r in items) / duration, 2),
            "cpwer_pct": round(sum(r["cpwer_pct"] * r["ref_words"] for r in der_items)
                               / sum(r["ref_words"] for r in der_items), 2) if der_items else None,
            "der_pct": round(sum(r["der_pct"] * r["duration_s"] for r in der_items)
                             / sum(r["duration_s"] for r in der_items), 2) if der_items else None,
            "speaker_count_exact": (f"{sum(r['hyp_speakers'] == r['ref_speakers'] for r in der_items)}/{len(der_items)}"
                                    if der_items else None),
            "latency_per_10s": round(sum(r["elapsed_s"] for r in items) / duration * 10, 3),
            "usd_per_hour": engine.usd_per_hour,
            "diarization": engine.diarization,
        })
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def score(samples: list[dict]) -> None:
    rows = []
    for sample in samples:
        for engine_id in ENGINES:
            path = cache_path(engine_id, sample["id"])
            if path.exists():
                rows.append(score_sample(sample, json.loads(path.read_text(encoding="utf-8"))))
    write_csv(OUT_DIR / "per_clip.csv", rows)
    summary = summarize(rows)
    write_csv(OUT_DIR / "summary.csv", summary)
    for line in summary:
        if line["language"] == "all":
            print(f"{line['engine']:32} {line['data']:9} WER {line['wer_pct']:6.2f}  cpWER {line['cpwer_pct']}  DER {line['der_pct']}  "
                  f"spk {line['speaker_count_exact']}  lat {line['latency_per_10s']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run", "score"])
    parser.add_argument("--engines", default="all")
    parser.add_argument("--samples", default="all", help="comma-separated sample ids, or 'all'")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    samples = load_samples()
    if args.samples != "all":
        wanted = set(args.samples.split(","))
        samples = [s for s in samples if s["id"] in wanted]
    if args.command == "run":
        engine_ids = list(ENGINES) if args.engines == "all" else args.engines.split(",")
        run(engine_ids, samples, args.force)
    score(samples)


if __name__ == "__main__":
    main()
