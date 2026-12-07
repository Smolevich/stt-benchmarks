#!/usr/bin/env bash
# Moonshine (ONNX), Vosk and GigaAM (PyTorch CPU) on an ARM64 board, run over SSH from the repo root, next to
# run_whispercpp.sh: same clips, same OUT_DIR layout, same scorer. See bench/arm/README.md.
set -euo pipefail

ENGINES="${ENGINES:-moonshine-tiny moonshine-base vosk-small}"
CLIPS="${CLIPS:-ru-real-01-proposal-opening en-real-01-proposal-opening}"
MANIFEST="${MANIFEST:-samples/manifest_dialogues_real.json}"
RUNS="${RUNS:-3}"
WORK_DIR="${WORK_DIR:-$HOME/stt-arm-work}"
VENV="${VENV:-$WORK_DIR/venv-py}"
OUT_DIR="${OUT_DIR:-results/arm/$(hostname -s)-$(date -u +%Y%m%dT%H%M%SZ)}"
MODE="${MODE:-all}"
# vosk as in the Mac run (docs/dialogues-2027.md); the exact set installed is saved to pip-freeze.txt.
PIP_PKGS="${PIP_PKGS:-vosk==0.3.44 useful-moonshine-onnx==20251121 httpx numpy}"
VOSK_URL=https://alphacephei.com/vosk/models

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

temp_c() {
  local zone=/sys/class/thermal/thermal_zone0/temp
  [[ -r "$zone" ]] && awk '{printf "%.1f", $1/1000}' "$zone" || echo null
}

languages_of() {  # Moonshine has no Russian model and GigaAM v2 no English one, as on the Mac.
  case $1 in moonshine-*) echo en ;; gigaam-v2-*) echo ru ;; *) echo "ru en" ;; esac
}

prepare() {
  [[ -x "$VENV/bin/python" ]] || python3 -m venv "$VENV"
  "$VENV/bin/pip" install --quiet $PIP_PKGS
  "$VENV/bin/pip" freeze >"$OUT_DIR/pip-freeze.txt"
  mkdir -p .cache/models/vosk
  local name
  for name in vosk-model-small-ru-0.22 vosk-model-small-en-us-0.15; do
    [[ -d ".cache/models/vosk/$name" ]] && continue
    curl -fL --retry 3 -o "$WORK_DIR/$name.zip" "$VOSK_URL/$name.zip"
    python3 -m zipfile -e "$WORK_DIR/$name.zip" .cache/models/vosk/
  done
  # Download the Moonshine weights now, so run 1 does not time the download.
  "$VENV/bin/python" -c 'from moonshine_onnx import MoonshineOnnxModel as M; M(model_name="moonshine/tiny"); M(model_name="moonshine/base")'
  log "prepared: venv, Vosk models, Moonshine weights"
}

run_one() {
  local engine=$1 clip=$2 lang=$3 wav=$4 rep=$5
  local dir="$OUT_DIR/runs/${engine}__${clip}__r${rep}"
  mkdir -p "$dir"
  local t0; t0=$(temp_c)
  /usr/bin/time -v -o "$dir/time.txt" "$VENV/bin/python" bench/arm/py_engine.py --engine "$engine" \
    --lang "$lang" --wav "$wav" --timings "$dir/timings.json" \
    </dev/null >"$dir/transcript.txt" 2>"$dir/engine.log" || log "$engine failed: $dir (kept for scoring)"
  cat >"$dir/meta.json" <<EOF
{"model": "$engine", "clip": "$clip", "language": "$lang", "repetition": $rep, "threads": $(nproc),
 "wav": "$wav", "weights": "$engine", "temp_start_c": $t0, "temp_end_c": $(temp_c)}
EOF
  log "done $engine $clip r$rep"
}

measure() {
  local clips; clips=$(python3 bench/arm/score_run.py clips --manifest "$MANIFEST" --ids $CLIPS)
  for engine in $ENGINES; do
    while read -r clip lang mp3; do
      [[ " $(languages_of "$engine") " == *" $lang "* ]] || continue
      local wav="$OUT_DIR/audio/$(basename "${mp3%.*}").wav"
      if [[ ! -f "$wav" ]]; then
        mkdir -p "$OUT_DIR/audio"
        ffmpeg -nostdin -v error -y -i "$mp3" -ar 16000 -ac 1 -c:a pcm_s16le "$wav"
      fi
      for rep in $(seq 1 "$RUNS"); do run_one "$engine" "$clip" "$lang" "$wav" "$rep"; done
    done <<<"$clips"
  done
  python3 bench/arm/score_run.py score --manifest "$MANIFEST" --run-dir "$OUT_DIR"
}

main() {
  [[ -f "$MANIFEST" ]] || die "run from the stt-benchmarks repo root ($MANIFEST not found)"
  mkdir -p "$OUT_DIR" "$WORK_DIR"
  case "$MODE" in
    prepare) prepare ;;
    run) measure ;;
    all) prepare; measure ;;
    *) die "MODE must be all, prepare or run" ;;
  esac
}

main "$@"
