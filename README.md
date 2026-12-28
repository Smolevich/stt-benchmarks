# STT Benchmarks — RU + EN, voice memos and dialogues

## 2027 edition: 24 engines on two-speaker dialogues, WER + diarization (Dec 2026)

New set, new question: not only *what* was said, but *who* said it. 10 dialogue clips (13 min):
4 synthetic two-voice dialogues rendered with ElevenLabs TTS (TTS model `eleven_v4`; exact text and speaker timeline),
and 4 clips of **real human speech** — the LibriVox multi-voice readings of Chekhov's *The
Proposal* in Russian and in English (public domain, a different volunteer per character, stage
directions read by a narrator) — plus 2 **filmed** clips (1.5 min) of a U.S. Senate hearing with the
speaker on camera and an official hearing record as the reference (public domain), scored as a
separate group. Methodology, sources, licences and what was *not* run:
[docs/dialogues-2027.md](docs/dialogues-2027.md).

### TL;DR (2027)

- **On clean read dialogue, engines differ little on words and a lot on speakers.** On this small
  set 16 of the 24 engines in the main table below land within 1.5–2.9% WER on real read speech (the
  eight other small on-device models in `summary.csv` are not counted), while cpWER
  (who said what) ranges from 1.5% to 39% and DER (who spoke when) from 3.8% to 86%.
- **ElevenLabs Scribe v2 and v3 lead on both axes**: 1.5–1.6% WER and cpWER, ~3.9% DER on real
  speech, speaker count right on every clip. v3 is not measurably better than v2 here
  (v3 1.0% vs v2 1.6% on Russian, 2.0% vs 1.4% on English — inside the noise). Even the
  deprecated Scribe v1 is close behind (2.0% WER, 4.0% DER): the reason to migrate off it is the
  deprecation, not accuracy on this set.
- **AssemblyAI is the strong second for diarization** (cpWER ≈ WER, DER 10–14%), and STT-3.7 is
  the best English model in the set (0.7% WER) — but 5.1% on Russian.
- **Gemini attributes words to speakers well, but its timestamps are unreliable.** Gemini 3.8 Flash /
  4 Hydrogen / 4 Carbon add almost no attribution errors (cpWER ≈ WER, ~2%), but the turn times they
  write themselves drift, giving 27–79% DER on real speech. With one prompt and model-written
  timestamps, use them for "who said what", not for timelines or subtitles.
- **Deepgram merges similar voices**: Nova-3 found the right number of speakers on 3 of 4 clips
  per set; its cpWER is 10.5% (real) and 20.6% (synthetic) against a plain WER of 3–4%, so most
  of its error is words given to the wrong person.
- **Filmed hearing (spontaneous speech, interruptions, 2–3 people on camera):** Scribe v3 / v1 and
  Gemini 4 Hydrogen 1.9% cpWER, AssemblyAI STT-3.7 4.2% with 9% DER; Deepgram Nova-3 and Nova-2
  heard one person where there were two or three (cpWER 45–106%, over 100% means each misattributed
  word is charged twice: deleted from its speaker and inserted into another). Two clips, 1.5 min —
  an illustration, not a ranking.
- **Sber's GigaAM, run locally, is close to the best cloud engines on Russian.** GigaAM v2 CTC got 1.6%
  WER on the real Russian play (Scribe v3 1.0%, Scribe v2 1.6%) and 0.0% on the synthetic Russian
  clips; GigaAM v4 CTC (Nov 2026, Russian + English) also 1.6% on Russian, 2.9% on the English play
  and 6.8% on the Senate video. 0.2–0.3 s per 10 s on the Mac mini CPU, 2.0–2.6 GB peak memory
  (PyTorch). No diarization.
- **Cohere Transcribe 2 (open weights, Apache 2.0, 07.12.2026) is the best local English model here,
  but has no Russian.** The 2B model got 1.0% WER on the English play (only AssemblyAI STT-3.7 is
  lower, 0.7%) and 1.5% on the Senate video; the 450M nano 1.7% and 2.3%. 0.23 / 0.11 s per 10 s on
  the Mac mini GPU (MPS, bf16), 5.9 / 2.5 GB peak memory. No diarization.
- **TinyASR (GPL-3.0) is the smallest local model in this table: 38 MB, on the CPU.** 5.7% WER on
  the Russian play (Parakeet 5.5%), 5.3% on the English one (Parakeet 2.0%), 8.4% on the Senate video.
  About 0.11 s per 10 s of audio, timed under background load ³, 0.3 GB peak memory. No diarization.
- **Groq's hosted Whisper dropped whole passages on Russian** (17.6–18.3% WER on real RU), while
  the *same weights* run locally via MLX gave 3.4%. Fastest engine in the set (0.06 s per 10 s),
  but check long Russian audio for silent gaps.

| Engine | WER real RU | WER real EN | WER synthetic | cpWER real | DER real | Speakers right (real) | WER video | cpWER video | DER video | s / 10 s audio | $ / hour |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Cohere Transcribe 2, 2B (local) ² | — | 1.0% | 1.6% | — | — | — | 1.5% | — | — | 0.23 | 0 |
| ElevenLabs Scribe v2 | 1.6% | 1.4% | 0.0% ⚠ | 1.5% | 3.9% | 4/4 | 4.2% | 4.2% | 5.6% | 0.36 | 0.2 |
| ElevenLabs Scribe v3 | 1.0% | 2.0% | 1.4% ⚠ | 1.6% | 3.8% | 4/4 | 1.9% | 1.9% | 5.6% | 0.58 | 0.2 |
| GigaAM v2 CTC (Sber, local) ¹ | 1.6% | — | 0.0% | — | — | — | — | — | — | 0.33 | 0 |
| Cohere Transcribe 2 nano, 450M (local) ² | — | 1.7% | 2.1% | — | — | — | 2.3% | — | — | 0.11 | 0 |
| Gemini 4 Hydrogen (prompted) | 1.6% | 1.9% | 0.9% | 1.8% | 68.2% | 4/4 | 1.9% | 1.9% | 55.1% | 1.84 | tokens |
| ElevenLabs Scribe v1 (deprecated) | 1.6% | 2.4% | 0.5% ⚠ | 2.0% | 4.0% | 4/4 | 1.9% | 1.9% | 5.6% | 0.44 | 0.2 |
| Gemini 3.8 Flash (prompted) | 2.8% | 1.7% | 0.9% | 2.2% | 79.5% | 4/4 | 3.0% | 2.3% | 37.5% | 1.22 | tokens |
| Gemini 4 Carbon (prompted) | 2.4% | 2.2% | 0.9% | 2.3% | 27.2% | 4/4 | 4.2% | 4.2% | 26.7% | 1.41 | tokens |
| GigaAM v4 CTC (Sber, local) | 1.6% | 2.9% | 2.1% | — | — | — | 6.8% | — | — | 0.22 | 0 |
| GPT Audio mini (prompted) | 3.2% | 2.0% | 0.9% | 20.3% | 86.2% | 2/4 | 3.8% | 38.0% | 93.6% | 0.65 | tokens |
| GigaAM v2 RNN-T (Sber, local) ¹ | 2.6% | — | 0.5% | — | — | — | — | — | — | 0.33 | 0 |
| AssemblyAI STT-3.7 | 5.1% | 0.7% | 0.9% | 2.9% | 13.5% | 4/4 | 4.2% | 4.2% | 9.0% | 0.86 | 0.21 |
| Fish Audio transcribe-1 | 3.9% | 1.9% | 0.9% | — | — | — | 2.3% | — | — | 0.24 | 0.36 |
| Whisper large-v3-turbo (MLX, local) | 3.4% | 2.2% | 1.4% | — | — | — | 3.8% | — | — | 0.51 | 0 |
| AssemblyAI Universal-2 | 3.2% | 2.5% | 1.4% | 2.9% | 10.1% | 4/4 | 4.9% | 5.3% | 12.4% | 0.59 | 0.15 |
| GigaAM v4 RNN-T (Sber, local) | 2.4% | 3.2% | 2.8% | — | — | — | 8.4% | — | — | 0.24 | 0 |
| Parakeet TDT 0.6B v3 (MLX, local) | 5.5% | 2.0% | 1.7% | — | — | — | 5.7% | — | — | 0.16 | 0 |
| Deepgram Nova-3 | 4.1% | 3.7% | 3.3% | 10.5% | 21.1% | 3/4 | 6.1% | 106.4% | 66.1% | 0.19 | 0.46 |
| Voxtral Small 24B (prompted) | 7.3% | 1.5% | 2.1% | 39.1% | 43.3% | 3/4 | 2.3% | 34.6% | 70.0% | 0.63 | tokens |
| Deepgram Nova-2 | 6.7% | 3.7% | 3.3% | 12.4% | 17.7% | 2/4 | 5.3% | 45.1% | 29.9% | 0.16 | 0.26 |
| TinyASR en-ru-uk, 38 MB (local) ³ | 5.7% | 5.3% | 1.7% | — | — | — | 8.4% | — | — | 0.11 ³ | 0 |
| Whisper large-v3-turbo (Groq) | 17.6% | 2.9% | 1.4% | — | — | — | 3.8% | — | — | 0.06 | 0.04 |
| Whisper large-v3 (Groq) | 18.3% | 2.9% | 0.9% | — | — | — | 4.9% | — | — | 0.10 | 0.111 |

Sorted by WER on all real clips. Hesitation sounds (um, uh) are not scored (rescored 04.12.2026;
real-EN WER moved by 0.1–0.3 points for engines that write them out). ⚠ = ElevenLabs Scribe on ElevenLabs TTS (vendor self-bias).
"—" = the engine has no diarization (or, for GigaAM v2, no English model). ¹ Russian only: its "synthetic" is the two Russian clips.
GigaAM (added 07.12.2026) runs on the Mac mini CPU in PyTorch, 20 s pause-cut chunks; v2 is pip `gigaam` 0.1.0 (the
2026 edition's models), v4 is GigaAM 1.0 from GitHub (`323ca698`), e2e head. Full numbers: `results/dialogues_2027/summary.csv`,
² English only (14 languages, no Russian): "synthetic" is the two English clips, and the row sits by its English WER.
Cohere Transcribe 2 (added 08.12.2026) runs in transformers (git `c11c14b5`) on MPS in bf16; see docs/dialogues-2027.md.
³ [TinyASR](https://github.com/dkaraush/tinyasr) at `39021c5` (GPL-3.0-or-later), measured 27.12.2026 on the same
Mac mini M4 Pro: CPU, 4 threads, called through a small external CLI. Its speed is not a like-for-like
comparison with the other rows: they were timed on 03–08.12.2026, TinyASR later and with other jobs running
(load average 4–10). How to build and run it, and a same-day control: docs/dialogues-2027.md.
per clip: `per_clip.csv`, raw transcripts with word timings: `results/dialogues_2027/raw/`.

![WER on dialogues](plots/dialogues_wer.png)
![Speaker attribution](plots/dialogues_diarization.png)
![Speed vs accuracy](plots/dialogues_latency_wer.png)

Reproduce:

```bash
pip install -r requirements.txt  # + parakeet-mlx for the local Parakeet row
python bench/generate_dialogues.py        # synthetic set (ELEVENLABS_API_KEY); audio is committed
python bench/align_references.py          # real-set speaker timeline (local, no keys)
ELEVENLABS_API_KEY=... ASSEMBLYAI_API_KEY=... DEEPGRAM_API_KEY=... GROQ_API_KEY=... \
FISH_AUDIO_API_KEY=... OPENROUTER_API_KEY=... python bench/dialogue_bench.py run --engines all
python bench/dialogue_bench.py score && python bench/plot_dialogues.py
```

---

## 2026 edition: 17 models on live voice memos

Hands-on benchmark of 17 speech-to-text models on 20 live voice memos (10 RU + 10 EN), recorded on iPhone Voice Memos and run on a Mac mini M4 Pro. Comparing local (mlx-whisper, GigaAM, Parakeet, Moonshine, Sense Voice, T-one) against cloud (Groq Whisper Turbo, ElevenLabs Scribe v1, ElevenLabs Scribe v1 experimental, Fish Audio `transcribe-1`, Deepgram Nova-3 and Nova-2).

Companion to the LinkedIn carousel and blog post — link added once published.

## TL;DR

**ElevenLabs Scribe v1 experimental is the strongest model in both languages.** 11.5% WER on RU and 11.5% WER on EN (clean subset). Same provider's `scribe_v1` (the older default) gives 23.1% on RU — two-times worse — so the API parameter alone makes the biggest difference. Architecture (AR vs NAR), specialization, runtime, and cloud-vs-local all matter less than the model version.

**But "newer" is not automatically "better": Deepgram's flagship Nova-3 came out behind its own predecessor Nova-2 on Russian** — 24.0% vs 18.6% WER clean, a 5.4-point gap on identical audio. On English the two are 20.9% vs 18.5%, a 2.4-point gap that sits right at this bench's noise floor, so read the Russian result as the finding and the English one as "no advantage". Either way, upgrading to the newer model ID would not have helped here — the opposite of the ElevenLabs case.

See `results/summary.csv` for full ranking; `results/consolidated.json` for raw transcripts.

## What's inside

```
bench/
  stt_landscape_bench.py     # main bench runner (model registry, multiple runners)
  wer_eval.py                 # WER/CER calculator
  mix_noise.py                # noisy takes from the clean TTS masters (fixed SNR + seed)
  consolidate_results.py      # merge multiple bench runs into one summary
  plot_ar_vs_nar.py           # generates the AR vs NAR explainer diagram
  plot_stt_landscape.py       # latency × WER scatter plot from CSV
samples/
  recording-script.md         # what to record — 20 scenarios with full text
  manifest.template.json      # reference text for 20 samples, paths to fill in
  manifest.example.json       # example manifest with edge-tts smoke-test samples
  manifest_synthetic.json     # committed TTS-generated RU + EN synthetic set
  manifest_synthetic_noise.json # RU + HY masters plus scripted noise levels
  manifest_silero_*.json      # committed independent RU synthetic control sets
results/
  consolidated.json           # all runs deduplicated, with transcripts
  summary.csv                 # medians by (model, language)
  synthetic_consolidated.json # latest curated synthetic benchmark snapshot
  synthetic_summary.csv       # latest curated synthetic summary
plots/
  ar_vs_nar.png               # generated illustration of AR vs NAR concept
```

Live audio files are **not included** — they're personal voice recordings. TTS-generated synthetic audio is committed separately under `samples/synthetic/` because it contains no personal voice data. To reproduce the primary benchmark on your own voice, see "Reproducing the bench" below.

## Final numbers (8 sample × 3 runs, WER clean)

WER clean excludes `*-04-digits` and `*-07-names` — those two samples push WER to 70-95% across all models because Whisper normalizes "twenty" → "20" and doesn't know identifiers like `smolevich_voice_bot`. The artifact is real but masks model differences.

Every number below is **WER clean** — the two stress samples are excluded from every row. The `Data` column says which sweep a row comes from; see the caveat under the tables before ranking across sweeps.

### Russian — 15 models tested

| # | Model | Where | Data | Latency / 10s | WER | CER |
|---|---|---|---|---|---|---|
| 1 | ElevenLabs Scribe v1 experimental | cloud | May 2026 | 0.82 s | **11.5%** | 10.1% |
| 2 | Groq Whisper L-v3 Turbo | cloud | May 2026 | 0.21 s | 17.9% | 15.6% |
| 3 | GigaAM v2 CTC | local | May 2026 | 0.42 s | 18.2% | 17.8% |
| 4 | Deepgram Nova-2 | cloud | Aug 2026 | 0.99 s | 18.6% | 14.9% |
| 5 | mlx-whisper-large-v3-turbo | local | May 2026 | 0.69 s | 19.4% | 17.3% |
| 6 | mlx-whisper-medium | local | May 2026 | 0.96 s | 20.0% | 13.1% |
| 7 | GigaAM v2 RNN-T | local | May 2026 | 0.49 s | 21.0% | 18.9% |
| 8 | Parakeet TDT v3 (mlx) | local | May 2026 | 0.22 s | 21.0% | 15.2% |
| 9 | Deepgram Nova-3 (`language=multi`) | cloud | Aug 2026 | 0.83 s | 21.5% | 14.1% |
| 10 | Fish Audio transcribe-1 | cloud | Aug 2026 | 0.42 s | 22.9% | 14.3% |
| 11 | ElevenLabs Scribe v1 (legacy) | cloud | May 2026 | 0.93 s | 23.1% | 22.0% |
| 12 | Deepgram Nova-3 (`language=ru`) | cloud | Aug 2026 | 0.95 s | 24.0% | 14.9% |
| 13 | mlx-whisper-large-v3 | local | May 2026 | 1.34 s | 24.3% | 16.3% |
| 14 | T-one | local | May 2026 | 3.16 s | 28.5% | 20.8% |
| 15 | mlx-whisper-small | local | May 2026 | 0.52 s | 28.8% | 17.6% |

### English — 14 models tested

| # | Model | Where | Data | Latency / 10s | WER | CER |
|---|---|---|---|---|---|---|
| 1 | ElevenLabs Scribe v1 experimental | cloud | May 2026 | 0.63 s | **11.5%** | 7.8% |
| 2 | ElevenLabs Scribe v1 | cloud | May 2026 | 0.62 s | 12.7% | 8.4% |
| 3 | Fish Audio transcribe-1 | cloud | Aug 2026 | 0.31 s | 15.0% | 7.9% |
| 4 | Groq Whisper L-v3 Turbo | cloud | May 2026 | 0.16 s | 15.0% | 7.8% |
| 5 | mlx-whisper-large-v3-turbo | local | May 2026 | 0.52 s | 15.5% | 8.1% |
| 6 | mlx-whisper-large-v3 | local | May 2026 | 0.97 s | 17.1% | 8.7% |
| 7 | mlx-whisper-medium | local | May 2026 | 0.72 s | 17.7% | 7.4% |
| 8 | Parakeet TDT v3 (mlx) | local | May 2026 | 0.18 s | 17.9% | 10.0% |
| 9 | Deepgram Nova-3 (`language=multi`) | cloud | Aug 2026 | 0.70 s | 17.9% | 9.7% |
| 10 | Deepgram Nova-2 | cloud | Aug 2026 | 0.77 s | 18.5% | 9.1% |
| 11 | Deepgram Nova-3 (`language=en`) | cloud | Aug 2026 | 0.73 s | 20.9% | 9.3% |
| 12 | mlx-whisper-small | local | May 2026 | 0.41 s | 22.4% | 11.5% |
| 13 | Moonshine base | local | May 2026 | 2.26 s | 24.7% | 14.2% |
| 14 | Sense Voice small | local | May 2026 | 1.38 s | 31.7% | 17.4% |

`mlx` after Parakeet means it ran via the [`parakeet-mlx`](https://github.com/senstella/parakeet-mlx) community port. Through `transformers` (PyTorch CPU) the same model gives 23.0% RU / 21.7% EN at 1.15-1.48 s latency — see "Runtime matters" below.

**Caveat on the `Data` column — do not rank tightly across sweeps.** The May 2026 rows are the original article sweep; that raw data is no longer in the repo. The Aug 2026 rows (Fish Audio, Deepgram) are medians over the committed `results/consolidated.json`, 8 clean samples × 3 runs. The two are *not* interchangeable: recomputing a May row from today's committed data moves it a lot — ElevenLabs Scribe v1 experimental, for example, comes out at 6.0% RU rather than 11.5%, because the committed re-runs kept only one run per sample for the older models. Differences of a few points between a May row and an Aug row are therefore not meaningful. Rows within the same sweep are comparable, and `results/summary.csv` plus the [GitHub Pages report](https://smolevich.github.io/stt-benchmarks/) are internally consistent throughout.

## What I found

1. **Model version is the biggest delta.** `scribe_v1` → `scribe_v1_experimental` cuts RU WER from 23.1% to 11.5% — same provider, same API, different `model_id`. If you use ElevenLabs Scribe in production and never re-checked which version, you may be sitting on 2× the error rate.

2. **Runtime is the second-biggest delta on Apple Silicon.** Parakeet TDT v3 through generic `transformers.pipeline` (PyTorch CPU) → 1.48 s, 21.7% WER (EN). Same weights through `parakeet-mlx` (Apple Silicon native) → 0.18 s, 17.9% WER. 8× faster, 3.8 points more accurate. If you're benchmarking NAR models on a Mac without their native runtime, your numbers are wrong.

3. **Specialization wins by less than it first appears.** GigaAM (RU-only, Sber) at 18.2% beat Parakeet (multilingual NAR, NVIDIA) at 21.0% on RU — 2.8 points gap. Earlier (before MLX) Parakeet was at 23.0% and the gap was 4.8 points; runtime hid part of it.

4. **Cloud vs local is mostly noise on quality.** Best local model (mlx-whisper-large-v3-turbo) gives 19.4% RU / 15.5% EN. Best cloud (Groq Whisper Turbo) gives 17.9% / 15.0%. Difference of 1.5 points RU and 0.5 EN — within run-to-run variance on a small sample. **Latency** is the real cloud advantage: Groq is fastest by a wide margin thanks to LPU hardware.

5. **Parakeet TDT v3 is competitive on EN — but only with the right runtime.** With MLX, it sits right next to Whisper-medium (17.9% vs 17.7%) at one-quarter the latency (0.18 s vs 0.72 s). It's a viable local NAR option on Apple Silicon.

6. **Multilingual NAR models lose to specialized models on a language they aren't tuned for.** Sense Voice (Alibaba, 50+ languages) gave 31.7% WER on English — worst in the set. Specialization clearly matters.

7. **The newer model version can be the worse one — check, don't assume (Deepgram).** Finding #1 says upgrade your model version; Deepgram is the counter-example that makes the point sharper: *test it, don't trust the version number.* Nova-3, Deepgram's current flagship, came out **behind** its own predecessor Nova-2 on Russian — 24.0% vs 18.6% WER clean, 5.4 points on identical audio. On English the gap is 20.9% vs 18.5%, which is at the noise floor and should be read as "no gain", not "a loss". Switching Nova-3 to `language=multi` (the mode Deepgram's docs recommend for non-English) buys 2.4 points on RU, to 21.5% — also at the noise floor, so the multilingual mode is not the fix for Russian that the docs imply. Latency is 0.70-0.99 s per 10 s of audio, in the same band as ElevenLabs Scribe and well behind Groq.

8. **One query parameter decides whether Deepgram is competitive on English.** The runner sends `smart_format=true`, Deepgram's recommended production default. Turning it off — same audio, same models, 3 runs, clean subset — moves EN from 17.9% to **14.6%** for Nova-3 multilingual (−3.3 points) and from 18.5% to 15.7% for Nova-2 (−2.8 points). At 14.6% Nova-3 multilingual edges past Fish Audio (15.0%) instead of trailing the whole cloud field. Nova-3 with `language=en` barely moves (20.9% → 20.7%), so the effect is specific to the multilingual and Nova-2 paths. On **Russian the flag changes nothing at all** — on the digits sample the transcript is byte-identical with it on and off. Keeping `smart_format=on` is a defensible default, but it is a real ~3-point tax on the English numbers above, not a rounding artifact.

## Synthetic noise set — what noise does, and where the metric lies (Sep 2026)

Separate, **synthetic** audio set `elevenlabs_sarah_noise`: one Russian and one Armenian text
written for this set, spoken by ElevenLabs (voice Sarah, TTS model `eleven_v3` — pinned in the
manifest as `tts_model`), committed as **clean masters**. The noisy takes are produced from those
masters by [`bench/mix_noise.py`](bench/mix_noise.py) — white noise at a declared SNR, plus a
narrowband ring tone on two of the three, fixed RNG seed. Noise is a parameter of the bench, not
a property of a file.

Both texts are deliberately number-dense (a quarterly business report; library opening hours),
which is why finding #3 below is the loudest thing in the table.

Median WER over 3 runs, per case. `⚠` marks vendor self-bias: ElevenLabs Scribe is listening to
ElevenLabs' own TTS, so its rows are **not** comparable with the rest of the column.

| Engine | HY clean | HY +8 dB | HY −3 dB | RU clean | RU +8 dB | Latency / 10 s |
|---|---|---|---|---|---|---|
| ElevenLabs Scribe v1 ⚠ | 2.3% | 2.3% | 2.3% | 20.3% | 23.7% | 0.65-3.63 s |
| ElevenLabs Scribe v1 experimental ⚠ | 2.3% | 2.3% | 2.3% | 20.3% | 23.7% | 0.62-4.34 s |
| **Deepgram Nova-3 (`language=hy` / `ru`)** | **47.7%** | **43.2%** | **54.5%** | 30.5% | 30.5% | 0.53-1.55 s |
| Groq Whisper large-v3 (full) | 59.1% | 95.5% | 75.0% | 25.4% | 25.4% | 0.25-0.56 s |
| Groq Whisper large-v3 **turbo** | 63.6% | 54.5% | 77.3% | 25.4% | 25.4% | 0.13-0.22 s |
| Deepgram Nova-3 (`language=multi`) | 111.4% | 127.3% | 100.0% | 33.9% | 32.2% | 0.41-0.73 s |
| Deepgram Nova-2 | HTTP 400 | HTTP 400 | HTTP 400 | 32.2% | 32.2% | 0.59-0.77 s |
| Fish Audio `transcribe-1` | 136.4% | 136.4% | 118.2% | 25.4% | 22.0% | 0.51-0.77 s |

What it says:

1. **On Armenian, Deepgram Nova-3 with an explicit `hy` is the best engine that isn't reading its
   own TTS** — 43-55% WER across all three noise levels, ahead of both Whisper sizes by 12-40
   points, and the only row here that barely degrades between clean and −3 dB. It is also the
   slowest of the non-Scribe engines on this set (0.53-1.55 s per 10 s).
2. **`whisper-large-v3` does not reliably beat its `turbo` variant — when it loses, it loses by
   truncating.** On `hy-02-noise` the full model returned only the first sentence in all three
   runs (90.9 / 95.5 / 97.7% WER, CER 82-87%), while turbo transcribed the whole take, identically,
   three times (54.5% WER, CER 18.9%). On the two other Armenian cases the full model is ahead by
   2-4 points, and on Russian the two land on the same WER (25.4% clean and noisy alike). A different text on the same set
   gave the opposite ordering, so treat "bigger Whisper is better on non-English" as a hypothesis
   this bench cannot settle on five cases — and watch CER, not just WER, to tell truncation apart
   from mishearing.
3. **The Russian rows are a formatting artefact end to end — and semantic WER does not absorb it.**
   Every engine hears the text correctly; they disagree on how to *write* it. The reference says
   "четыре миллиона восемьсот тысяч", "девять тридцать", "семнадцати ноль-ноль"; the engines return
   `4 миллиона 800 тысяч` / `4 800 000` / `4800 1000`, `9:30` / `9.30` / `9 30`, `17:00` / `17.00` /
   `1 700`. Semantic WER ([`bench/rescore_semantic.py`](bench/rescore_semantic.py),
   `--audio-set elevenlabs_sarah_noise`) only partly helps: Nova-3 30.5% → 22.2%, Nova-2 and
   Nova-3 multi 32-33% → 27.8%, Fish 23.7% → 23.1%, while Whisper (25.4% → 25.9%) and Scribe
   (21.2% → 21.3%) do not move at all. The normalizer in this repo collapses plain numerals but
   not compound money, ordinals, or clock times, so on a text like this the gap stays in the
   number. **On Armenian semantic normalization changes nothing** (Δ 0.0 for every engine but
   Nova-3, −2.3), so the Armenian column is the model's actual hearing.
4. **Armenian is a coverage question before it is an accuracy one.** Deepgram Nova-2 rejects
   `language=hy` with HTTP 400 on every request; Nova-3 `language=multi` and Fish Audio return
   transliterated Latin/Persian text at 100-136% WER. Only Whisper (both sizes), Deepgram Nova-3
   with an explicit `hy`, and ElevenLabs Scribe produce Armenian script at all.
5. **The self-bias row is exactly as suspicious as expected.** Scribe reads its own TTS at 2.3%
   WER on Armenian — an order of magnitude below every other engine, and flat across clean,
   +8 dB and −3 dB, which no honest listener would be — while on the *live* human set it sits at
   11.5-23.1%. Its Russian rows (20.3-23.7%) are high only because of finding #3: the transcript
   is correct, the number formatting is not. Published here, flagged in the data, not to be ranked
   against the others.

Caveats: single voice, one text per language, five cases — this set is a *directional* probe, not
a ranking. Synthetic numbers are never pooled with the live-voice tables above; they live under
their own `audio_set_id` and their own noise level in `results/summary.csv`.

## Reproducing the bench

You need a Mac (Apple Silicon recommended for mlx-whisper) or any Linux machine for the non-MLX models.

### 1. Install

```bash
git clone https://github.com/<your-handle>/stt-benchmarks
cd stt-benchmarks

# Main env (mlx-whisper)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# For NAR models (GigaAM, Parakeet, Moonshine, Sense Voice) — needs Python 3.11 + torch 2.5
python3.11 -m venv .venv-nar
source .venv-nar/bin/activate
pip install -r requirements-nar.txt
```

### 2. Record samples

Open `samples/recording-script.md`. It lists 20 scenarios with the text for each. Record on iPhone Voice Memos (or any recorder), save as `.m4a`/`.mp3`/`.wav`, name them `ru-01-clean.m4a` ... `en-10-podcast.m4a`, and put them in `samples/audio/`.

Sanity check: each file should have mean volume ≥ -70 dB. Silent recordings give 100% WER and pollute results.

```bash
for f in samples/audio/*.m4a; do
  ffmpeg -i "$f" -af "volumedetect" -f null /dev/null 2>&1 | grep mean_volume
done
```

### 3. Update manifest

Copy `samples/manifest.template.json` to `samples/manifest.json`. Verify each `path` points to your recorded file.

### 4. Run

```bash
# Local mlx-whisper (Apple Silicon)
python bench/stt_landscape_bench.py \
  --samples samples/manifest.json \
  --models mlx-whisper-small,mlx-whisper-medium,mlx-whisper-large-v3-turbo,mlx-whisper-large-v3 \
  --warmup 1 --runs 3

# Cloud (set keys in env)
GROQ_API_KEY=... ELEVENLABS_API_KEY=... python bench/stt_landscape_bench.py \
  --samples samples/manifest.json \
  --models groq-whisper-large-v3-turbo,elevenlabs-scribe-v1-experimental,elevenlabs-scribe-v1 \
  --cloud-sleep-s 4 --warmup 1 --runs 3

# Deepgram — free $200 signup credit, no credit card. See docs/deepgram.md
DEEPGRAM_API_KEY=... python bench/stt_landscape_bench.py \
  --samples samples/manifest.json \
  --models deepgram-nova-3,deepgram-nova-3-multi,deepgram-nova-2 \
  --cloud-sleep-s 0.5 --warmup 1 --runs 3

# Yandex SpeechKit — service-account API key with scope yc.ai.speechkitStt.execute
YANDEX_API_KEY=... python bench/stt_landscape_bench.py \
  --samples samples/manifest.json \
  --models yandex-general,yandex-general-rc \
  --cloud-sleep-s 0.5 --warmup 1 --runs 3

# NAR models (use venv with torch 2.5)
.venv-nar/bin/python bench/stt_landscape_bench.py \
  --samples samples/manifest.json \
  --models gigaam-v2-ctc,gigaam-v2-rnnt,parakeet-tdt-0.6b-v3-mlx,parakeet-tdt-0.6b-v3,sensevoice-small,transformers-moonshine-base,t-one \
  --warmup 1 --runs 3
```

### 5. Consolidate

```bash
python bench/consolidate_results.py
```

Produces `results/consolidated_<timestamp>.json` (all runs deduped) and `consolidated_summary_<timestamp>.csv` (medians). Those timestamped files are gitignored working output — the committed snapshots are separate copies, so promote them by hand:

```bash
TS=<timestamp printed above>
cp results/consolidated_$TS.json         results/consolidated.json
cp results/consolidated_$TS.json         results/synthetic_consolidated.json
cp results/consolidated_summary_$TS.csv  results/summary.csv
cp results/consolidated_summary_$TS.csv  results/synthetic_summary.csv
```

`bench/build_pages.py` and the GitHub Pages workflow read the committed copies, not the timestamped ones.

## Methodology

- **Hardware**: Mac mini M4 Pro, 64 GB RAM, no discrete GPU.
- **Primary audio**: 20 voice memos recorded on iPhone (one speaker, m4a, 48 kHz mono, ~10-25 s each). **This is the most unbiased dataset** — real microphone, natural prosody, genuine speaker habits. Live voice numbers are the primary ranking signal.
- **Synthetic audio**: secondary TTS-generated control sets (`elevenlabs_rachel_mixed` via ElevenLabs Rachel, Silero RU voices, and `elevenlabs_sarah_noise` — RU + HY masters with scripted noise levels from `bench/mix_noise.py`). Added for reproducibility (live audio is not committed — it's personal voice / PII) and to illustrate how TTS-generated audio can shift model rankings due to clean audio characteristics and potential vendor self-bias. **Do not treat synthetic results as the final benchmark.** See [docs/methodology.md](docs/methodology.md) for a detailed explanation.
- **Scenarios**: clean room, fast speech, whisper, street noise, numbers spoken as words, proper names/identifiers, code-switching RU↔EN, podcast pace, short commands, long sentence with subordinate clauses.
- **Metric**: WER and CER via Levenshtein distance on lowercased, punctuation-stripped text. No advanced normalization (numerals vs words, etc.) — see "Limitations".
- **Reps**: 1 warmup + 3 measured runs per (model, sample), report medians.
- **Cloud rate limits**: 4 sec sleep between cloud requests to dodge Groq free-tier limits.
- **WER clean**: subset excluding `*-04-digits` and `*-07-names` to remove the dominant noise of word-vs-digit normalization mismatch.

## Limitations

- **Single speaker, single recording device.** Results are biased toward the bench operator's voice and an iPhone's mic. Other speakers, accents, and devices will give different numbers.
- **Small sample size.** 10 sample × 3 runs per language. Confidence intervals are wide — treat differences smaller than ~2 points WER as noise.
- **Synthetic data has TTS bias.** TTS audio is cleaner and acoustically simpler than real speech. If a TTS provider and an STT provider share training data, modeling assumptions, or audio preprocessing pipelines, synthetic audio can make that provider's STT look artificially strong — vendor self-bias. ElevenLabs Scribe evaluated on ElevenLabs-generated audio is a direct example. Synthetic results are treated as reproducibility/control evidence only; **live human voice remains the primary benchmark.** See [docs/methodology.md](docs/methodology.md) for details.
- **No number-word normalization.** Whisper-family models normalize "двадцать" → "20", but our reference text keeps "двадцати". On digit-heavy samples this inflates WER artificially by 5-15 points. We mitigated by reporting "WER clean" without those samples; for "WER full" see `results/consolidated.json`. Deepgram writes numbers as digits too — on Russian it does so regardless of `smart_format`, so the flag is not the cause and turning it off does not help.
- **Deepgram runs with `smart_format=true`, which costs it ~3 points on English.** This is a deliberate choice (it is the vendor's production default), not a neutral one, and unlike the digit artifact above it is *not* absorbed by the clean subset — see finding #8. Numbers for the flag turned off are quoted there; they are not in `results/consolidated.json`, which only holds the `smart_format=on` sweep.
- **Cloud rate limits and prices differ per provider.** The bench sleeps `--cloud-sleep-s` before each cloud request; 4 s is needed for the Groq free tier, 0.5 s is plenty for Deepgram (50 concurrent REST requests) and Fish Audio.
- **Yandex SpeechKit gets re-encoded OggOpus, not the original file.** The runner transcodes every clip with ffmpeg to mono 48 kHz OggOpus at 64 kbit/s (the container SpeechKit's REST API takes natively) before upload, and the transcode is inside the timed region. Clips of at most 29.5 s (ffprobe duration) go through sync REST v1, whose hard limit is 30 s / 1 MB; longer clips, and clips whose duration ffprobe cannot read, go through async v3 with inline content (no Object Storage bucket) and explicit text normalization, which adds polling time — do not compare that clip's latency with the sync ones. Only `ru` and `en` are accepted; other languages fail the sample instead of falling back to auto-detect. The committed runs were made with the first runner version (head `1d73d70`), whose v3 parser kept only `finalRefinement` events; this affects only the one async clip (`ru-02-noise`, 32.9 s, 6 runs), raw v3 responses were not saved, and it was not re-run. The 8 kHz set describes the source recordings: SpeechKit still receives 48 kHz Opus, so it is not a native 8 kHz input test. Russian only — EN and the dialogue sets were not run. Raw runs are in `results/yandex_*.json` (not merged into `consolidated.json`). `general:rc` returned the same transcript as `general` on 164 of 166 paired runs in December 2026, so the two rows are effectively one model.
- **T-one is out-of-domain on wideband audio.** T-one is a streaming CTC model explicitly trained for telephony (8 kHz narrowband). Our pipeline feeds it 48 kHz `.m4a` files (which its internal `miniaudio` decoder downsamples to 8 kHz, or fails to decode entirely depending on format). It produces poor WER on this benchmark because the clean iPhone audio is completely out of its training distribution. This is a deliberate inclusion to show domain mismatch, not a model bug.
- **RAM measurement is unreliable for mlx-whisper.** mlx uses memory-mapped weights; our peak RSS sampler only sees anonymous pages. Real per-model RAM is likely 1.5-2× higher than reported.
- **NAR models other than Parakeet run on PyTorch CPU without MPS.** GigaAM, Moonshine, Sense Voice — none have an MLX-native port we used here. Their latency numbers reflect "unaccelerated PyTorch on M4 Pro", not "best achievable Apple Silicon latency".
- **Cloud latency includes network round-trip from Hetzner Frankfurt** for ElevenLabs and Groq. Different geos will see different cloud latency.

## Detailed docs

- [docs/methodology.md](docs/methodology.md) — why live voice is the most unbiased source, what synthetic is for, and how TTS-induced bias can distort rankings.
- [docs/commands.md](docs/commands.md) — bench / consolidate / plot invocations.
- [docs/environments.md](docs/environments.md) — two venvs (Python 3.12 vs 3.11) and which models live where.
- [docs/architecture.md](docs/architecture.md) — runner registry, caches, latency metric, how to add a model.
- [docs/deepgram.md](docs/deepgram.md) — Deepgram key + `DEEPGRAM_API_KEY`, the three registered model IDs, pricing, and the raw-body API quirk.

## Files in `results/`

- `consolidated.json` — every (model, sample, run) row deduplicated by latest timestamp. Contains both reference and hypothesis text — you can recompute WER yourself with `wer_eval.py` to verify our numbers.
- `summary.csv` — medians by (model, language). Drop into a spreadsheet.
- `synthetic_consolidated.json` / `synthetic_summary.csv` — latest committed synthetic snapshot used by the GitHub Pages report. Timestamped `results/stt_landscape_2026*.json/csv` files are working outputs and stay ignored.

## License

MIT. Bench code, scripts, and manifest text are MIT-licensed (see `LICENSE`). The findings and methodology summary above are CC-BY 4.0 — credit the repo if you reuse the conclusions.

## Author

Stas Shupilkin — building voice-ai SaaS, runs [@smolevich_voice_bot](https://t.me/smolevich_voice_bot).
- Site: voice.smolevich.com
- LinkedIn: in/stanislav-shupilkin-59482bb4

If you record your own bench using this rig and get different numbers, open an issue or PR — I'd love to compare.
