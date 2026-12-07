# Raspberry Pi 4 runs (Mythic Beasts, 2026-12-04/05)

Board: Raspberry Pi 4 Model B Rev 1.1, 4 GB, Cortex-A72 4 × 1.5 GHz, governor `ondemand`,
NFS root. OS: Raspbian 12 (bookworm) — **32-bit userland (armhf) on a 64-bit kernel** (`uname -m`
is `aarch64`, `dpkg --print-architecture` is `armhf`). whisper.cpp v1.9.5 (`d1be6fde`), 4 threads,
`-nt -mc 0`, default beam 5 / best-of 5, same clips and scorer as the Mac mini rows.

| Dir | Binary | Runs |
|---|---|---|
| `pi4-aarch64-static-20261204T233332Z` | 64-bit static `whisper-cli`, cross-built in Docker `linux/arm64` (Debian 12, GCC 12.2), `GGML_NATIVE=OFF GGML_CPU_ARM_ARCH=armv8-a+crc -mtune=cortex-a72`, OpenMP; recipe and sha256 in the dir | base + turbo q5_0, both clips, 3 each |
| `pi4-armhf-20261204T232604Z` | native 32-bit build by `run_whispercpp.sh` on the board, `GGML_NATIVE=ON`, linked with `-latomic` | base both clips × 3; turbo q5_0 RU × 1 |

The aarch64 numbers are the ARM64 reference; the armhf ones show what the stock 32-bit OS gives.

## Results (median of runs)

| Binary | Model | Clip | Load, s | Recognition, s | RTF | Peak RSS, MiB | WER |
|---|---|---|---|---|---|---|---|
| aarch64 | base | RU | 0.40 | 114.5 | 0.93 | 292 | 23.15 % |
| aarch64 | base | EN | 0.40 | 102.1 | 0.80 | 292 | 12.12 % |
| aarch64 | turbo q5_0 | RU | 1.21 | 995.4 | 8.12 | 803 | 5.09 % |
| aarch64 | turbo q5_0 | EN | 1.22 | 980.3 | 7.65 | 803 | 3.70 % |
| armhf | base | RU | 0.41 | 133.7 | 1.09 | 288 | 22.22 % |
| armhf | base | EN | 0.41 | 115.2 | 0.90 | 289 | 12.12 % |
| armhf | turbo q5_0 | RU (1 run) | 1.23 | 1438.6 | 11.73 | 799 | 5.56 % |

Clips: RU 122.6 s, EN ~128 s. RTF spread over 3 runs ≤ 2.5 %. WER on aarch64 matches the Docker
arm64 smoke exactly; armhf differs slightly (different float paths), so does not compare 1:1.

- Where the time goes (turbo RU, aarch64): encoder 177 s per 30 s window (885 s of 985 s);
  base: encoder 11 s per window, beam-search decode ~52 s.
- Thermals (`thermal_monitor.csv`, every 5 s): max 60.3 °C, `get_throttled=0x0` in every sample,
  1.5 GHz held throughout — no throttling over ~2 h of full load.
- Native build on the board (armhf, `-j4`): ~5.4 min for `whisper-cli` from a clean tree
  (23:26:05 → 23:31:27 in `run-attempt1-link-failed.log`; the relink with `-latomic` took 4 s).

## Gotchas found on the board

- 32-bit userland: the native build compiles but fails to link with
  `undefined reference to __atomic_load_8` (64-bit atomics on armhf). `CMAKE_EXE_LINKER_FLAGS=-latomic`
  does not help (it lands before the objects); this works:
  `CMAKE_EXTRA="-DCMAKE_C_STANDARD_LIBRARIES=-latomic -DCMAKE_CXX_STANDARD_LIBRARIES=-latomic"`.
  Log of the failed link: `build-attempt1-link-failed.log`.
- A 64-bit binary runs on the 64-bit kernel without any arm64 packages if it is fully static; a
  static link with OpenMP needs `-DOpenMP_gomp_LIBRARY=…/libgomp.a`.
- The board's clock booted at 2023-07-29 (no NTP), so `apt-get update` rejected the release files
  until the date was set by hand.
- `env-run.txt` in the aarch64 dir lists the board's own (armhf) compiler; the compiler that built
  the binary is in `build-flags.txt`.

## 2026-12-07/08: all small models, arm64 userland (`pi4-aarch64-native-20261207T204614Z`)

Same board model (Pi 4 Model B, 4 GB, Cortex-A72 × 4 @ 1.5 GHz), now with a **64-bit Debian 12 userland**
(`dpkg --print-architecture` → `arm64`), whisper.cpp built natively by `run_whispercpp.sh`
(`GGML_NATIVE=ON`), Python engines by `run_py_engines.sh`. 4 threads, 3 runs per model and clip.
Mac vs board table: `mac_vs_pi4.md` (from `bench/arm/mac_vs_board.py`).

| Model | Clip | Recognition, s | RTF (median, min–max) | Peak RSS, MiB | WER |
|---|---|---|---|---|---|
| whisper.cpp tiny | RU | 44.3 | 0.361 (0.356–0.365) | 186 | 57.41 % |
| whisper.cpp tiny | EN | 42.5 | 0.331 (0.329–0.337) | 186 | 23.57 % |
| whisper.cpp base | RU | 121.2 | 0.989 (0.987–1.003) | 294 | 23.15 % |
| whisper.cpp base | EN | 168.4 | 1.313 (1.096–1.316) | 295 | 12.12 % |
| whisper.cpp small | RU | 353.4 | 2.882 (2.881–3.785) | 760 | 16.20 % |
| whisper.cpp small | EN | 348.5 | 2.719 (2.667–2.727) | 761 | 26.26 % |
| whisper.cpp turbo q5_0 | RU | 1015.7 | 8.285 (8.148–8.400) | 805 | 5.09 % |
| whisper.cpp turbo q5_0 | EN | 998.6 | 7.790 (7.756–7.795) | 805 | 3.70 % |
| Moonshine tiny | EN | 26.6 | 0.207 (0.207–0.212) | 437 | 17.17 % |
| Moonshine base | EN | 51.5 | 0.402 (0.400–0.402) | 740 | 11.45 % |
| Vosk small | RU | 28.4 | 0.231 (0.231–0.233) | 303 | 18.98 % |
| Vosk small | EN | 33.6 | 0.262 (0.261–0.264) | 291 | 21.21 % |

WER was identical across the 3 runs for every row. GigaAM v2/v4: run in progress, added separately.
Base on arm64-native is slower than the 04.12 static aarch64 binary (RTF 0.99/1.31 vs 0.93/0.80):
different build (native GCC vs cross-built static with OpenMP); not investigated.
