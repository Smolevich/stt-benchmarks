# whisper.cpp on ARM64 Linux (Raspberry Pi 4, cloud ARM)

Reproducible CPU-only run of the two whisper.cpp models from the dialogue bench on an ARM64
board over SSH: **base** and **large-v3-turbo q5_0**, on one Russian and one English public
LibriVox clip (`ru-real-01-proposal-opening`, `en-real-01-proposal-opening`, ~2 min each,
reference text in `samples/manifest_dialogues_real.json`).

What it measures per (model, clip, repetition):

| Metric | Source |
|---|---|
| model load time | `whisper_print_timings: load time` |
| recognition time | whisper.cpp `total time − load time` (decode of the 16 kHz WAV, no ffmpeg in it) |
| RTF | recognition time / audio duration (from the WAV header) |
| peak RSS | `/usr/bin/time -v` → `Maximum resident set size` (kbytes / 1024 = **MiB**; the summary shows the median and the max over repetitions, `peak_rss_mib_max`) |
| wall time | `/usr/bin/time -v`, process start to exit, cross-check |
| WER | `bench/text_norm.py` + `bench/wer_eval.py` — same normalisation as `dialogue_bench.py`, so the numbers sit next to the Mac mini rows |
| SoC temperature | `/sys/class/thermal/thermal_zone0/temp` before and after each run |

Pinned:

- whisper.cpp **v1.9.5** = `d1be6fde11ac6e0407606b4e42fe72d34add8037` (same version as the Mac run).
  `MODELS="tiny base small large-v3-turbo-q5_0"` runs all four whisper.cpp sizes of the Mac table.
- Weights from `huggingface.co/ggerganov/whisper.cpp`, checked against the HF LFS sha256
  (hashes in the script): `ggml-base.bin` (f16, 148 MB), `ggml-large-v3-turbo-q5_0.bin`
  (q5_0, 574 MB); `tiny` is pinned too for a 1 GB board.
- Decoding flags as on the Mac: `-l <lang> -nt -mc 0`, defaults otherwise; threads `-t $THREADS`
  (default `nproc`).
- Build: Release, static, `GGML_NATIVE=ON` (compiler targets the board's own CPU), no GPU/NPU.

## Run on the board

```bash
# Debian / Raspberry Pi OS / Ubuntu, aarch64
sudo apt-get update && sudo apt-get install -y git cmake build-essential ffmpeg python3 curl time
git clone https://github.com/Smolevich/stt-benchmarks && cd stt-benchmarks
git checkout arm-whispercpp-bench
bench/arm/run_whispercpp.sh                    # ≈ build 5–15 min on a Pi 4, then 2 models × 2 clips × 3 runs
```

Knobs (env): `THREADS`, `RUNS` (default 3; median reported), `MODELS` (`tiny base
large-v3-turbo-q5_0`), `CLIPS`, `WORK_DIR` (build + weights, default `~/stt-arm-work`), `OUT_DIR`
(default `results/arm/<host>-<utc>`), `CMAKE_EXTRA`, `MODE` (`all` default, `prepare`, `run`).

Output in `OUT_DIR`: `summary.csv` (median per model × clip), `runs.jsonl` (every run, with the
transcript and whisper.cpp's `system_info` line: NEON / dotprod / fp16 actually used), `env.txt`
(CPU, features, RAM, cgroup limit, governor, Pi throttling flags, compiler, CMake flags),
`build.log`, raw `runs/*/` (transcript, whisper log, GNU time report).

### Moonshine, Vosk and GigaAM on the same board

`bench/arm/run_py_engines.sh` runs the Python engines with the Mac run's own adapters
(`bench/dialogue_engines.py`, called once per process by `bench/arm/py_engine.py`), into the same
`OUT_DIR` layout, scored by the same `score_run.py` (load and recognition time come from
`timings.json` instead of whisper.cpp's log). Moonshine is English only, GigaAM v2 Russian only.

```bash
sudo apt-get install -y python3-venv
OUT_DIR=results/arm/<run> bench/arm/run_py_engines.sh       # venv, Vosk models, Moonshine weights, 3 runs each
# GigaAM v2 needs torch<=2.5.1 and v4 torch>=2.6, so each gets its own venv:
python3 -m venv ~/stt-arm-work/venv-g2 && ~/stt-arm-work/venv-g2/bin/pip install gigaam==0.1.0 httpx numpy
VENV=~/stt-arm-work/venv-g2 ENGINES="gigaam-v2-ctc gigaam-v2-rnnt" MODE=run OUT_DIR=results/arm/<run> bench/arm/run_py_engines.sh
python3 bench/arm/mac_vs_board.py results/arm/<run>          # Mac mini vs board table
```

### If the native build fails

GCC 12 (Debian 12 / Pi OS bookworm) does not know newer cores; on an Apple-M4 Docker VM
`GGML_NATIVE=ON` fails with `inlining failed … vfmaq_f16 … target specific option mismatch`.
Pin the ISA instead and keep the flag in the write-up (it is recorded in `env.txt`):

```bash
CMAKE_EXTRA="-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a" bench/arm/run_whispercpp.sh        # Pi 4 / Cortex-A72 level
CMAKE_EXTRA="-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16" bench/arm/run_whispercpp.sh   # Neoverse N1 (Ampere Altra)
```

### 32-bit userland (Raspberry Pi OS / Raspbian armhf)

A 64-bit kernel with an armhf userland (`dpkg --print-architecture` → `armhf`) fails the link with
`undefined reference to __atomic_load_8`. Link libatomic after the objects:

```bash
CMAKE_EXTRA="-DCMAKE_C_STANDARD_LIBRARIES=-latomic -DCMAKE_CXX_STANDARD_LIBRARIES=-latomic" bench/arm/run_whispercpp.sh
```

That gives 32-bit numbers. For ARM64 numbers on such a board, run a static aarch64 `whisper-cli`
(recipe in `results/arm/pi4-aarch64-static-*/`) with `MODE=run`. Pi 4 results: `results/arm/README.md`.

### Memory-limited second run

To see whether a model fits a 1 GB device on a bigger board, run **only the model** under a
cgroup limit — it limits memory, not CPU, so it says nothing about a slower core. The build and
the weight download stay outside the limit: a build that dies on memory says nothing about the model.

```bash
export WORK_DIR=$HOME/stt-arm-work OUT_DIR=results/arm/pi4-memmax1g
MODE=prepare bench/arm/run_whispercpp.sh                      # no limit: build, weights, WAVs
sudo systemd-run --scope -p MemoryMax=1G -p MemorySwapMax=0 --uid="$USER" \
  env MODE=run WORK_DIR="$WORK_DIR" OUT_DIR="$OUT_DIR" bench/arm/run_whispercpp.sh
```

`env-run.txt` (a `MODE=run` pass; `env.txt` comes from `prepare`) records the cgroup scope from `/proc/self/cgroup` and `memory.max` / `memory.swap.max`
read in that scope (not the root `/sys/fs/cgroup`). An OOM kill shows up as a non-zero exit in
`runs/*/time.txt` and fails scoring for that run rather than scoring it as zero.

## What this does and does not say about a smart speaker

The board is a **CPU + RAM** reference only. A Yandex Station Midi (Amlogic A113X2, 1 GB RAM,
dedicated NPU) runs offline only smart-home voice commands on its NPU, not open dictation;
nothing here models its NPU, microphone array or audio front end. Report the three separately:
CPU throughput (this script), memory footprint (peak RSS, optional `MemoryMax` run), and
NPU / audio path (not measured). A Raspberry Pi is not an equivalent of the Station.

## Checked without hardware

Docker `--platform linux/arm64` (Debian bookworm, GCC 12) on a Mac mini M4 Pro, 4 pinned cores
(`--cpuset-cpus 0-3`), 4 GB limit, `GGML_CPU_ARM_ARCH=armv8-a`: builds, downloads and
hash-checks the weights, runs both clips, scores. Those timings are an Apple core in a VM, **not a Pi**: an arm64 container smoke on a Mac is not a Pi
run — they only prove the pipeline (04.12.2026, 1 run each):

| Model | Clip | Load | Recognition | RTF | Peak RSS, MiB | WER (Mac mini, Metal) |
|---|---|---|---|---|---|---|
| base | ru-real-01 | 0.07 s | 6.8 s | 0.056 | 294 | 23.15 % (23.61 %) |
| base | en-real-01 | 0.07 s | 5.8 s | 0.045 | 294 | 12.12 % (28.62 %) |
| large-v3-turbo q5_0 | ru-real-01 | 0.27 s | 213.5 s | 1.74 | 805 | 5.09 % (5.09 %) |
| large-v3-turbo q5_0 | en-real-01 | 0.30 s | 208.6 s | 1.63 | 805 | 3.70 % (3.70 %) |

At the `armv8-a` level (no dotprod, as on a Pi 4) the q5_0 turbo ran slower than real time even
on Apple cores; base EN WER differs from the Metal run on the same version and flags — the run
does not tell why.

**Open question:** the base EN WER gap (12.12 % vs 28.62 %) is unexplained. It is not an
"improvement from ARM" and must not be reported as one until the cause is found.
