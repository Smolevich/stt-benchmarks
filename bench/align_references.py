"""Build the speaker timeline (RTTM) and manifest for the real-speech dialogue clips.

The reference text is known (samples/dialogues/real/references.json); only the timing is not.
Local Whisper (MLX) transcribes the clip with word timestamps, the reference words are matched
to its words, and each matched reference word takes that timing; unmatched words are
interpolated between their matched neighbours. Only timing crosses over — the reference text
never takes Whisper's words — and Whisper is not scored on diarization, so it gains nothing.
Each word then inherits the speaker of the play turn it belongs to.

    python bench/align_references.py
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import difflib
import re

ALIGN_MODEL = "mlx-community/whisper-large-v3-turbo"
# Words of one turn closer than this are one segment; a longer pause inside a turn is
# silence, and scoring it as speech would charge every engine a miss it did not make.
MAX_GAP_S = 0.6
SILENCE_DB = -35
MIN_SILENCE_S = 0.25
LIBRIVOX_NOTES = (
    "Real human speech: LibriVox multi-voice dramatic readings of Chekhov's 'The Proposal' (RU original and "
    "EN translation), public domain. Each character is a different volunteer reader, stage directions are read "
    "by a narrator. Reference text is the book, adjudicated to what was actually read (see references.json). "
    "Speaker timeline from forced alignment of the reference text."
)


def norm_token(token: str) -> str:
    return re.sub(r"[^\w]", "", token.lower().replace("ё", "е"))


def whisper_words(audio: Path, language: str) -> list[dict]:
    import mlx_whisper

    result = mlx_whisper.transcribe(str(audio), path_or_hf_repo=ALIGN_MODEL, language=language,
                                    word_timestamps=True)
    return [w for seg in result["segments"] for w in seg.get("words", []) if norm_token(w["word"])]


def align(audio: Path, text: str, language: str) -> list[dict]:
    """Give every reference token a start/end by matching it to Whisper's timed words."""
    ref = text.split()
    hyp = whisper_words(audio, language)
    times: list[tuple[float, float] | None] = [None] * len(ref)
    matcher = difflib.SequenceMatcher(a=[norm_token(t) for t in ref], b=[norm_token(w["word"]) for w in hyp],
                                      autojunk=False)
    for block in matcher.get_matching_blocks():
        for k in range(block.size):
            word = hyp[block.b + k]
            times[block.a + k] = (float(word["start"]), float(word["end"]))
    return [{"text": token, "start": start, "end": end}
            for token, (start, end) in zip(ref, interpolate(times))]


def interpolate(times: list[tuple[float, float] | None]) -> list[tuple[float, float]]:
    """Fill unmatched words by spreading them evenly over the gap between matched neighbours."""
    filled = list(times)
    i = 0
    while i < len(filled):
        if filled[i] is not None:
            i += 1
            continue
        j = i
        while j < len(filled) and filled[j] is None:
            j += 1
        left = filled[i - 1][1] if i > 0 else (filled[j][0] if j < len(filled) else 0.0)
        right = filled[j][0] if j < len(filled) else left + 0.3 * (j - i)
        step = max(right - left, 0.0) / (j - i)
        for k in range(i, j):
            filled[k] = (left + (k - i) * step, left + (k - i + 1) * step)
        i = j
    return filled  # type: ignore[return-value]


def turn_segments(turns: list[list[str]], words: list[dict]) -> list[dict]:
    """Walk aligned words in order and cut them into per-speaker segments."""
    segments: list[dict] = []
    cursor = 0
    for speaker, text in turns:
        count = len(text.split())
        chunk = words[cursor:cursor + count]
        cursor += count
        if not chunk:
            continue
        start, end = chunk[0]["start"], chunk[0]["end"]
        for word in chunk[1:]:
            if word["start"] - end > MAX_GAP_S:
                segments.append({"speaker": speaker, "start": start, "end": end})
                start = word["start"]
            end = word["end"]
        segments.append({"speaker": speaker, "start": start, "end": end})
    if cursor != len(words):
        raise ValueError(f"aligned {len(words)} words but reference has {cursor}")
    return segments


def speech_regions(path: Path, total_s: float) -> list[tuple[float, float]]:
    """Non-silent stretches of the clip (ffmpeg silencedetect): Whisper word timings swallow
    pauses, so the aligned segments are clipped to where there is actually sound."""
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(path), "-af", f"silencedetect=noise={SILENCE_DB}dB:d={MIN_SILENCE_S}",
         "-f", "null", "-"],
        capture_output=True, text=True,
    ).stderr
    starts = [float(x) for x in re.findall(r"silence_start: ([\d.]+)", out)]
    ends = [float(x) for x in re.findall(r"silence_end: ([\d.]+)", out)]
    regions, cursor = [], 0.0
    for silence_start, silence_end in zip(starts, ends + [total_s] * (len(starts) - len(ends))):
        if silence_start > cursor:
            regions.append((cursor, silence_start))
        cursor = silence_end
    if cursor < total_s:
        regions.append((cursor, total_s))
    return regions


def clip_to_speech(segments: list[dict], regions: list[tuple[float, float]]) -> list[dict]:
    clipped = []
    for seg in segments:
        for start, end in regions:
            lo, hi = max(seg["start"], start), min(seg["end"], end)
            if hi - lo > 0.05:
                clipped.append({"speaker": seg["speaker"], "start": lo, "end": hi})
    return clipped


def duration_s(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
        check=True, capture_output=True, text=True,
    )
    return round(float(out.stdout.strip()), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=Path("samples/dialogues/real/references.json"))
    parser.add_argument("--audio-dir", type=Path, default=Path("samples/dialogues/real"))
    parser.add_argument("--manifest", type=Path, default=Path("samples/manifest_dialogues_real.json"))
    parser.add_argument("--set-id", default="librivox_proposal_2027")
    parser.add_argument("--group", default="real", help="summary group the clips are pooled into")
    parser.add_argument("--notes", default=LIBRIVOX_NOTES)
    args = parser.parse_args()

    refs = json.loads(args.references.read_text(encoding="utf-8"))
    samples = []
    for clip in refs["clips"]:
        audio = args.audio_dir / f"{clip['id']}.mp3"
        text = " ".join(t[1] for t in clip["turns"])
        segments = turn_segments(clip["turns"], align(audio, text, clip["language"]))
        segments = clip_to_speech(segments, speech_regions(audio, duration_s(audio)))
        rttm = args.audio_dir / f"{clip['id']}.rttm"
        rttm.write_text("".join(
            f"SPEAKER {clip['id']} 1 {s['start']:.3f} {s['end'] - s['start']:.3f} <NA> <NA> {s['speaker']} <NA> <NA>\n"
            for s in segments
        ), encoding="utf-8")
        source = refs["sources"][clip["language"]]
        samples.append({
            "id": clip["id"],
            "language": clip["language"],
            "path": str(audio),
            "rttm": str(rttm),
            "num_speakers": len({t[0] for t in clip["turns"]}),
            "text": text,
            "duration_s": duration_s(audio),
            "source_audio": source["audio"],
            "source_offset_s": clip["source_offset_s"],
            "license": source["audio_license"],
        })
        print(f"{clip['id']}: {len(segments)} segments, {samples[-1]['num_speakers']} speakers")

    manifest = {
        "audio_set_id": args.set_id,
        "notes": args.notes,
        "sample_defaults": {"synthetic": False, "group": args.group},
        "samples": samples,
    }
    args.manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
