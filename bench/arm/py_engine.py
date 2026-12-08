"""One recognition of one WAV by a Python on-device engine (Moonshine ONNX, Vosk, GigaAM) on the board.

    python3 bench/arm/py_engine.py --engine moonshine-tiny --lang en --wav X.wav --timings T.json > transcript.txt

Same engine code as the Mac run (`bench/dialogue_engines.py`), so only the CPU differs. Model load
and recognition are timed separately and written to --timings; run_py_engines.sh wraps the process
in GNU `time -v` for peak RSS, as it does for whisper-cli.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from bench import dialogue_engines as engines  # noqa: E402

MOONSHINE = {"moonshine-tiny": "moonshine/tiny", "moonshine-base": "moonshine/base"}
GIGAAM = {"gigaam-v2-ctc": "v2_ctc", "gigaam-v2-rnnt": "v2_rnnt", "gigaam-v4-ctc": "v4_ctc", "gigaam-v4-rnnt": "v4_rnnt"}
COHERE = {"cohere-transcribe-2": "CohereLabs/cohere-transcribe-2.0",
          "cohere-transcribe-2-nano": "CohereLabs/cohere-transcribe-2.0-nano"}


def load(engine: str, language: str):
    """Returns a (wav path -> text) callable with the weights already in memory."""
    if engine in MOONSHINE:
        run = engines.moonshine(MOONSHINE[engine])
        return lambda path: run(path, language).text
    if engine in GIGAAM:
        run = engines.gigaam(GIGAAM[engine])
        return lambda path: run(path, language).text
    if engine in COHERE:
        run = engines.cohere_transcribe(COHERE[engine])
        return lambda path: run(path, language).text
    if engine == "vosk-small":
        from vosk import Model, SetLogLevel

        SetLogLevel(-1)
        name = engines.vosk_model_name("vosk-model-small-{lang}", language)
        loaded = Model(str(engines.MODELS_DIR / "vosk" / name))
        return lambda path: engines.vosk_transcribe(loaded, path)
    raise SystemExit(f"unknown engine {engine}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True)
    parser.add_argument("--lang", required=True)
    parser.add_argument("--wav", required=True)
    parser.add_argument("--timings", type=Path, required=True)
    args = parser.parse_args()
    t0 = time.perf_counter()
    transcribe = load(args.engine, args.lang)
    t1 = time.perf_counter()
    text = transcribe(args.wav)
    t2 = time.perf_counter()
    args.timings.write_text(json.dumps({"load_s": t1 - t0, "recognize_s": t2 - t1}), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
