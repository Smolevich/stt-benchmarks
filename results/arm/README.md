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
