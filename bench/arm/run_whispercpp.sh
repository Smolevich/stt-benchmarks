#!/usr/bin/env bash
# whisper.cpp on an ARM64 Linux board (Raspberry Pi 4, cloud Ampere/Graviton), run over SSH from the
# repo root. Builds a pinned whisper.cpp for the board's own CPU, fetches hash-checked weights and
# measures load time, recognition time, RTF, peak RSS and WER. See bench/arm/README.md.
set -euo pipefail

# v1.9.5 — the version behind the Mac mini numbers in docs/dialogues-2027.md.
WHISPER_CPP_REF="${WHISPER_CPP_REF:-d1be6fde11ac6e0407606b4e42fe72d34add8037}"
WHISPER_CPP_URL="${WHISPER_CPP_URL:-https://github.com/ggml-org/whisper.cpp}"
MODELS="${MODELS:-base large-v3-turbo-q5_0}"
CLIPS="${CLIPS:-ru-real-01-proposal-opening en-real-01-proposal-opening}"
MANIFEST="${MANIFEST:-samples/manifest_dialogues_real.json}"
THREADS="${THREADS:-$(nproc)}"
# Run 1 also pays for reading the weights from disk; the median of 3 is what gets reported.
RUNS="${RUNS:-3}"
WORK_DIR="${WORK_DIR:-$HOME/stt-arm-work}"
MODEL_CACHE="${MODEL_CACHE:-$WORK_DIR/models}"
OUT_DIR="${OUT_DIR:-results/arm/$(hostname -s)-$(date -u +%Y%m%dT%H%M%SZ)}"
CMAKE_EXTRA="${CMAKE_EXTRA:-}"
# all = prepare + run; prepare = build, weights, WAVs (no measuring); run = measure + score only.
# Under a memory limit only `run` goes inside it, so a failed build says nothing about the model.
MODE="${MODE:-all}"

# Hugging Face LFS sha256 of ggerganov/whisper.cpp, same files the Mac run used.
declare -A MODEL_SHA256=(
  [tiny]=be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21
  [base]=60ed5bc3dd14eea856493d334349b405782ddcaf0028d4b5df4088345fba2efe
  [small]=1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b
  [large-v3-turbo-q5_0]=394221709cd5ad1f40c46e6031ca61bce88931e6e088c188294c6d5a55ffa7e2
)

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%S)" "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

preflight() {
  [[ -f "$MANIFEST" ]] || die "run from the stt-benchmarks repo root ($MANIFEST not found)"
  [[ "$(uname -m)" == aarch64 ]] || log "WARNING: $(uname -m), not aarch64 — numbers are not ARM numbers"
  for cmd in git cmake make c++ ffmpeg python3 curl sha256sum; do
    command -v "$cmd" >/dev/null || die "missing $cmd (Debian/Ubuntu: sudo apt-get install -y git cmake build-essential ffmpeg python3 curl time)"
  done
  # Captured first: `| grep -q` closes the pipe early, time dies of SIGPIPE and pipefail fails the check.
  local report; report=$(/usr/bin/time -v true 2>&1 || true)
  [[ "$report" == *"Maximum resident set size"* ]] || die "/usr/bin/time is not GNU time (sudo apt-get install -y time)"
}

temp_c() {
  local zone=/sys/class/thermal/thermal_zone0/temp
  [[ -r "$zone" ]] && awk '{printf "%.1f", $1/1000}' "$zone" || echo null
}

# Limits of the cgroup this process is in (from /proc/self/cgroup), not the root /sys/fs/cgroup.
cgroup_limits() {
  local rel dir file
  rel=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup 2>/dev/null || true)
  if [[ -z "$rel" ]]; then echo "--- cgroup: n/a (no cgroup v2 entry in /proc/self/cgroup)"; return; fi
  dir="/sys/fs/cgroup$rel"
  echo "--- cgroup scope: $rel"
  for file in memory.max memory.swap.max; do
    printf '%s: ' "$file"; cat "$dir/$file" 2>/dev/null || echo n/a
  done
}

snapshot_env() {
  local out="$OUT_DIR/${1:-env.txt}"
  {
    echo "date_utc: $(date -u +%FT%TZ)"
    echo "uname: $(uname -a)"
    grep -E '^PRETTY_NAME=' /etc/os-release || true
    echo "threads: $THREADS   runs: $RUNS   models: $MODELS"
    echo "whisper_cpp_ref: $WHISPER_CPP_REF   cmake_extra: $CMAKE_EXTRA"
    echo "--- lscpu"; lscpu 2>/dev/null || true
    echo "--- cpu features"; grep -m1 -E '^(Features|flags)' /proc/cpuinfo || true
    echo "--- device model"
    if [[ -r /proc/device-tree/model ]]; then tr -d '\0' </proc/device-tree/model; echo; else echo n/a; fi
    echo "--- memory"; grep -E '^(MemTotal|MemAvailable|SwapTotal)' /proc/meminfo
    cgroup_limits
    echo "--- governor"; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo n/a
    echo "--- throttled (Pi)"; vcgencmd get_throttled 2>/dev/null || echo n/a
    echo "--- temp_c"; temp_c; echo
    echo "--- compiler"; c++ --version | head -1; cmake --version | head -1
  } >"$out"
  log "environment -> $out"
}

build_whisper() {
  local src="$WORK_DIR/whisper.cpp"
  [[ -d "$src/.git" ]] || git clone --quiet "$WHISPER_CPP_URL" "$src"
  git -C "$src" fetch --quiet origin "$WHISPER_CPP_REF" 2>/dev/null || git -C "$src" fetch --quiet --tags origin
  git -C "$src" checkout --quiet --detach "$WHISPER_CPP_REF"
  [[ "$(git -C "$src" rev-parse HEAD)" == "$WHISPER_CPP_REF"* ]] || die "whisper.cpp is not at $WHISPER_CPP_REF"
  # GGML_NATIVE: -mcpu=native, so NEON/dotprod match the board it runs on. CPU only, no GPU/NPU.
  # shellcheck disable=SC2086
  cmake -S "$src" -B "$src/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF \
    -DWHISPER_BUILD_TESTS=OFF -DWHISPER_SDL2=OFF -DGGML_METAL=OFF $CMAKE_EXTRA >"$OUT_DIR/build.log" 2>&1 \
    || die "cmake configure failed, see $OUT_DIR/build.log"
  cmake --build "$src/build" --target whisper-cli -j "$(nproc)" >>"$OUT_DIR/build.log" 2>&1 \
    || die "build failed, see $OUT_DIR/build.log"
  grep -E '^(CMAKE_BUILD_TYPE|GGML_NATIVE|GGML_OPENMP|GGML_CPU_ARM_ARCH|BUILD_SHARED_LIBS):' \
    "$src/build/CMakeCache.txt" >>"$OUT_DIR/env.txt" || true
  log "whisper-cli built at $(git -C "$src" rev-parse --short HEAD)"
}

fetch_model() {
  local name=$1 file="$MODEL_CACHE/ggml-$1.bin" want="${MODEL_SHA256[$1]:-}"
  [[ -n "$want" ]] || die "no pinned sha256 for model $name"
  mkdir -p "$MODEL_CACHE"
  if [[ ! -f "$file" ]]; then
    log "downloading ggml-$name.bin"
    curl -fL --retry 3 -o "$file.part" "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-$name.bin"
    mv "$file.part" "$file"
  fi
  [[ "$(sha256sum "$file" | cut -d' ' -f1)" == "$want" ]] || die "sha256 mismatch for $file"
  echo "$file"
}

to_wav() {
  local mp3=$1 wav="$OUT_DIR/audio/$(basename "${1%.*}").wav"
  mkdir -p "$OUT_DIR/audio"
  # -nostdin: called inside `while read`, ffmpeg would otherwise eat the next clip line.
  ffmpeg -nostdin -v error -y -i "$mp3" -ar 16000 -ac 1 -c:a pcm_s16le "$wav"
  echo "$wav"
}

run_one() {
  local model=$1 weights=$2 clip=$3 lang=$4 wav=$5 rep=$6
  local dir="$OUT_DIR/runs/${model}__${clip}__r${rep}"
  mkdir -p "$dir"
  local t0; t0=$(temp_c)
  # -mc 0 as in the Mac run: with prior-window prompting whisper.cpp skips windows on dialogue.
  # No -np: it would also silence whisper_print_timings, which gives load vs recognition time.
  /usr/bin/time -v -o "$dir/time.txt" \
    "$WHISPER_CLI" -m "$weights" -l "$lang" -t "$THREADS" -nt -mc 0 -f "$wav" \
    </dev/null >"$dir/transcript.txt" 2>"$dir/whisper.log" || log "whisper-cli failed: $dir (kept for scoring)"
  cat >"$dir/meta.json" <<EOF
{"model": "$model", "clip": "$clip", "language": "$lang", "repetition": $rep, "threads": $THREADS,
 "wav": "$wav", "weights": "$(basename "$weights")", "temp_start_c": $t0, "temp_end_c": $(temp_c)}
EOF
  log "done $model $clip r$rep"
}

WHISPER_CLI="$WORK_DIR/whisper.cpp/build/bin/whisper-cli"

prepare() {
  build_whisper
  local clips; clips=$(python3 bench/arm/score_run.py clips --manifest "$MANIFEST" --ids $CLIPS)
  for model in $MODELS; do
    fetch_model "$model" >/dev/null
    while read -r clip lang mp3; do to_wav "$mp3" >/dev/null; done <<<"$clips"
  done
  log "prepared: whisper-cli, weights, WAVs (OUT_DIR=$OUT_DIR)"
}

measure() {
  [[ -x "$WHISPER_CLI" ]] || die "no whisper-cli at $WHISPER_CLI: run MODE=prepare first (same WORK_DIR)"
  local clips; clips=$(python3 bench/arm/score_run.py clips --manifest "$MANIFEST" --ids $CLIPS)
  for model in $MODELS; do
    local weights="$MODEL_CACHE/ggml-$model.bin"
    [[ -f "$weights" ]] || die "no weights $weights: run MODE=prepare first"
    while read -r clip lang mp3; do
      local wav="$OUT_DIR/audio/$(basename "${mp3%.*}").wav"
      [[ -f "$wav" ]] || die "no $wav: run MODE=prepare first (same OUT_DIR)"
      for rep in $(seq 1 "$RUNS"); do run_one "$model" "$weights" "$clip" "$lang" "$wav" "$rep"; done
    done <<<"$clips"
  done
  python3 bench/arm/score_run.py score --manifest "$MANIFEST" --run-dir "$OUT_DIR"
  log "results -> $OUT_DIR (summary.csv, runs.jsonl, env.txt)"
}

main() {
  preflight
  mkdir -p "$OUT_DIR"
  case "$MODE" in
    prepare) snapshot_env; prepare ;;
    run) snapshot_env env-run.txt; measure ;;
    all) snapshot_env; prepare; measure ;;
    *) die "MODE must be all, prepare or run" ;;
  esac
}

main "$@"
