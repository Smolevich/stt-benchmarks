"""Export the filmed clips for the blog article: speaker tracks and a word-level diff per engine.

    python bench/export_article_clips.py --out ../voice-ai/web/src/app/.../hearing-clips.json

Engine speaker labels ("speaker_0", "A", "S1") are mapped to reference people by which
reference words they got right, so a track drawn in a person's colour means "the engine
gave these words to this person". Several engine labels may map to one person: that is
exactly how a merged voice should look.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from dialogue_bench import MERGE_GAP_S, OUT_DIR, cache_path, normalize, read_rttm  # noqa: E402

REFERENCES = Path("samples/dialogues/video/references.json")
ENGINES = ["elevenlabs-scribe-v1", "assemblyai-stt-3.7", "deepgram-nova-3", "gemini-4-hydrogen"]
# Turns shown word by word: short back-and-forth where engines disagree on words and owners.
COMPARE_TURNS = {"en-video-01-hearing-rules": (5, 9), "en-video-02-hearing-current-job": (6, 10)}


def tokens(text: str) -> list[tuple[str, str]]:
    """(shown, normalized) per scored word; hesitation sounds vanish like in scoring.
    "that's" is scored as two words but shown once: the tail piece gets an empty label,
    or "'s" when it is the only part that differs."""
    out = []
    for raw in text.split():
        pieces = normalize(raw).split()
        out.extend((raw if k == 0 else "", piece) for k, piece in enumerate(pieces))
    return out


def align(ref: list[str], hyp: list[str]) -> list[tuple[int | None, int | None]]:
    """Levenshtein alignment as (ref index, hyp index) pairs; None marks a deletion or insertion."""
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost[i][j] = min(cost[i - 1][j] + 1, cost[i][j - 1] + 1,
                             cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    pairs: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1]


def reference_words(turns: list[list[str]]) -> list[dict]:
    return [{"shown": shown, "norm": norm, "speaker": speaker, "turn": t}
            for t, (speaker, text) in enumerate(turns) for shown, norm in tokens(text)]


def hypothesis_words(words: list[dict]) -> list[dict]:
    out = []
    for w in sorted(words, key=lambda w: w["start"]):
        for shown, norm in tokens(w["text"]):
            out.append({"shown": shown, "norm": norm, "label": w["speaker"], "start": w["start"], "end": w["end"]})
    return out


def map_labels(ref: list[dict], hyp: list[dict], pairs: list[tuple[int | None, int | None]]) -> dict[str, str]:
    votes: dict[str, dict[str, int]] = {}
    for i, j in pairs:
        if i is not None and j is not None and ref[i]["norm"] == hyp[j]["norm"]:
            row = votes.setdefault(hyp[j]["label"], {})
            row[ref[i]["speaker"]] = row.get(ref[i]["speaker"], 0) + 1
    return {label: max(row, key=row.get) for label, row in votes.items()}


def track(hyp: list[dict], owner: dict[str, str]) -> list[dict]:
    segments: list[dict] = []
    for w in hyp:
        speaker = owner.get(w["label"], "?")
        last = segments[-1] if segments else None
        if last and last["speaker"] == speaker and w["start"] - last["end"] <= MERGE_GAP_S:
            last["end"] = max(last["end"], w["end"])
        else:
            segments.append({"speaker": speaker, "start": w["start"], "end": w["end"]})
    return [{**s, "start": round(s["start"], 2), "end": round(s["end"], 2)} for s in segments]


def diff_span(ref: list[dict], hyp: list[dict], pairs, owner: dict[str, str], turns: tuple[int, int]) -> list[dict]:
    """Word ops for the chosen turns; insertions belong to the span they sit inside."""
    lo, hi = turns
    inside = [k for k, (i, _) in enumerate(pairs) if i is not None and lo <= ref[i]["turn"] < hi]
    ops = []
    for i, j in pairs[inside[0]:inside[-1] + 1]:
        r, h = (ref[i] if i is not None else None), (hyp[j] if j is not None else None)
        op = "ins" if r is None else "del" if h is None else "ok" if r["norm"] == h["norm"] else "sub"
        if (op == "ok" and not h["shown"]) or (op == "del" and not r["shown"] and ops and ops[-1]["op"] == "del"):
            continue
        ops.append({k: v for k, v in {
            "op": op,
            "ref": (r["shown"] or "’" + r["norm"]) if r else None,
            "hyp": (h["shown"] or "’" + h["norm"]) if h else None,
            "speaker": r["speaker"] if r else None,
            "heardAs": owner.get(h["label"], "?") if h else None,
        }.items() if v is not None})
    return ops


def metrics() -> dict[tuple[str, str], dict]:
    with (OUT_DIR / "per_clip.csv").open(encoding="utf-8") as handle:
        return {(r["engine"], r["sample"]): r for r in csv.DictReader(handle)}


def number(value: str) -> float | None:
    return float(value) if value not in ("", "None") else None


def export_clip(clip: dict, rows: dict) -> dict:
    ref = reference_words(clip["turns"])
    sample_id = clip["id"]
    reference_track = [{"speaker": speaker, "start": round(seg.start, 2), "end": round(seg.end, 2)}
                       for seg, _, speaker in read_rttm(f"samples/dialogues/video/{sample_id}.rttm")
                       .itertracks(yield_label=True)]
    lo, hi = COMPARE_TURNS[sample_id]
    engines = []
    for engine_id in ENGINES:
        cached = json.loads(cache_path(engine_id, sample_id).read_text(encoding="utf-8"))
        hyp = hypothesis_words(cached["words"])
        pairs = align([w["norm"] for w in ref], [w["norm"] for w in hyp])
        owner = map_labels(ref, hyp, pairs)
        row = rows[(engine_id, sample_id)]
        engines.append({
            "id": engine_id,
            "speakersFound": len({w["label"] for w in hyp}),
            "wer": number(row["wer_pct"]), "cpwer": number(row["cpwer_pct"]), "der": number(row["der_pct"]),
            "track": track(hyp, owner),
            "compare": diff_span(ref, hyp, pairs, owner, (lo, hi)),
        })
    return {
        "id": sample_id,
        "offset": clip["source_offset_s"],
        "speakers": sorted({s for s, _ in clip["turns"]}, key=[s for s, _ in clip["turns"]].index),
        "reference": reference_track,
        "compareTurns": [{"speaker": s, "text": t} for s, t in clip["turns"][lo:hi]],
        "engines": engines,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    refs = json.loads(REFERENCES.read_text(encoding="utf-8"))
    rows = metrics()
    data = {"source": refs["sources"]["en"], "clips": [export_clip(c, rows) for c in refs["clips"]]}
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
