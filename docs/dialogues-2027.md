# Dialogue bench 2027 — methodology

Run on 03.12.2026. Code: [`bench/dialogue_bench.py`](../bench/dialogue_bench.py) (runner + scoring),
[`bench/dialogue_engines.py`](../bench/dialogue_engines.py) (one function per provider),
[`bench/generate_dialogues.py`](../bench/generate_dialogues.py) (synthetic set),
[`bench/align_references.py`](../bench/align_references.py) (speaker timeline of the real set),
[`bench/plot_dialogues.py`](../bench/plot_dialogues.py) (figures).

## Why a new set

The 2026 sets are single-speaker voice memos. Most production audio that needs a transcript
(calls, meetings, interviews, podcasts) has two or more people, and the question "who said it"
is as important as "what was said". This set measures both.

## Data

| Set | Clips | Audio | Speakers | Reference text | Speaker timeline |
|---|---|---|---|---|---|
| `elevenlabs_dialogues_2027` (synthetic) | 4 (2 RU, 2 EN) | 3.2 min | 2 per clip, distinct ElevenLabs voices; one RU pair is two male voices | exact: the script | exact: one TTS take per turn, joined with fixed pauses |
| `librivox_proposal_2027` (real) | 4 (2 RU, 2 EN) | 8.3 min | 2–3 per clip: volunteer readers, stage directions read by a narrator | book text, adjudicated to what was read | aligned (see below) |

**Real speech source.** Chekhov's one-act play *The Proposal* (1888) recorded by LibriVox volunteers
as a multi-voice dramatic reading — once in Russian ([«Предложение»](https://archive.org/details/predlozhenie_1404_librivox),
Public Domain Mark 1.0) and once in English, translation by Julius West
([The Proposal](https://archive.org/details/proposal_0901_librivox), public domain). Each character
is a different person recorded on their own microphone. Texts:
[ru.wikisource](https://ru.wikisource.org/wiki/Предложение_(пьеса,_Чехов)),
[en.wikisource](https://en.wikisource.org/wiki/The_Proposal_(Anton_Chekhov)). The same two scenes
are cut from both languages: the opening (Chubukov + Lomov + narrator) and the land quarrel
(Lomov + Natalya). Offsets are in `samples/dialogues/real/references.json`.

Why not public-domain films: films such as *His Girl Friday* (1940) are in the public domain, but
there is no verified transcript of them — only machine subtitles. A benchmark reference built from
an engine's own output would grade engines against each other, not against the truth. A
published play read aloud gives real human voices *and* an authoritative text.

**Filmed set (added 04.12.2026).** Two clips (55 s and 36 s) from the U.S. Senate Judiciary
subcommittee hearing *Oversight of A.I.: Rules for Artificial Intelligence* (16 May 2023):
Senator Kennedy questioning Christina Montgomery, Gary Marcus and Sam Altman. Spontaneous speech
with interruptions, laughter and room microphones, and every speaker is on camera with a name
plate — which is why it was picked: a reader can *see* who is talking while the engines' speaker
tracks play. Video: the committee's own feed
([senate.gov ISVP](https://www.senate.gov/isvp/?comm=judiciary&type=arch&filename=judiciary051623),
offsets 6942.8–6998.2 s and 7092.8–7129.2 s), a work of the U.S. Government (17 U.S.C. 105,
public domain; not the C-SPAN copy). Reference: the official hearing record
[S. Hrg. 118-37](https://www.govinfo.gov/content/pkg/CHRG-118shrg52706/html/CHRG-118shrg52706.htm),
same 3-of-5 adjudication rule — 7 changes, all false starts and repetitions the stenographer
smoothed out ("to, to, to", "I make, no", "Cool"), listed in `samples/dialogues/video/references.json`.
Re-checked against the audio after a reader asked whether the clips hold more speech than the
record: every word an engine added was played back in a short window through Whisper large-v3
and Parakeet as two more listeners. None reaches 3 of 5 (Kennedy's "All right" under
Montgomery, a Marcus "No-" that is Kennedy's "and at"), so the reference is complete; the five
candidates are kept in `checked_unchanged` with who heard what.
Speaker timeline: same alignment as the real set (`bench/align_references.py --group video`).
Scored as its own group (`data = video`) so it does not move the read-speech numbers. Two clips
are an illustration, not a ranking.

**Reference adjudication.** Readers deviate from the book ("I've only come" for "I've come only").
The book text is changed only where at least 3 of 5 engines agree on the same different reading;
all 18 changes are listed in `references.json` → `adjudications`. One deliberate exception:
Chekhov's nonce forms «Уважай Степаныч… Степан Уважаемыч» stay as written even though 4 of 5
engines "correct" the second one into «уважаемый».

**Speaker timeline of the real clips.** Local Whisper large-v3-turbo (MLX) gives word timestamps;
reference words are matched to its words and take their timing (unmatched words are
interpolated), each word inherits the speaker of its play turn, and segments are clipped to
non-silent audio (`ffmpeg silencedetect`, −35 dB, 0.25 s). Only timing crosses over, never text,
and the local Whisper is not scored on diarization. ElevenLabs forced alignment would have been
the cleaner choice; none of the available keys has that permission.

## Metrics

- **WER / CER** — `bench/wer_eval.py` Levenshtein on normalized text (lowercase, no punctuation,
  ё→е, British→American spelling, name transliteration variants, hesitation sounds um/uh/hmm
  dropped — added 04.12.2026 with the filmed set; real-EN WER moved 0.1–0.3 points for the
  engines that write them out). Numbers: references spell
  numbers as spoken; when the engine wrote a listed spoken number as digits (`NUMBER_FORMS`),
  the reference takes the digit form. A wrong number is still an error. WER is pooled:
  all word errors / all reference words of the group.
- **cpWER** — concatenated minimum-permutation WER (CHiME-6): each reference speaker's words
  against the words of the hypothesis speaker it maps to, best one-to-one mapping. Answers
  "who said what" without timestamps, so it is fair to LLMs too. cpWER = WER means speaker
  attribution added no errors.
- **DER** — `pyannote.metrics` diarization error rate, collar 0.25 s, overlap scored.
  Answers "who spoke when". Hypothesis segments: consecutive words of one speaker, gaps
  ≤ 0.5 s merged. For prompted LLMs each turn's start/end (as the model wrote them) are
  spread evenly over its words.
- **Latency per 10 s** — wall time of one request (upload + queue + inference + download)
  / audio length × 10, from one Mac mini over a home connection. One run per clip.
- **Price** — list price for pre-recorded audio on 03.12.2026 (see table below).

## Engines

| Engine | API id | Diarization | $/audio hour | Source |
|---|---|---|---|---|
| ElevenLabs Scribe v3 | `scribe_v3` | yes (`diarize=true`) | 0.20 | elevenlabs.io/docs/overview/models, /pricing/api |
| ElevenLabs Scribe v2 | `scribe_v2` | yes | 0.20 | same |
| ElevenLabs Scribe v1 (deprecated) | `scribe_v1` | yes | 0.20 | same; kept because existing integrations still call it |
| AssemblyAI STT-3.7 | `assemblyai-stt-3-7` | yes (`speaker_labels`) | 0.21 | assemblyai.com/docs/getting-started/models |
| AssemblyAI Universal-2 | `universal-2` | yes | 0.15 | same |
| Deepgram Nova-3 | `nova-3` | yes (`diarize=true`) | 0.46 | deepgram.com/pricing (Aug 2026) |
| Deepgram Nova-2 | `nova-2` | yes | 0.26 | same |
| Groq Whisper large-v3-turbo | `whisper-large-v3-turbo` | no | 0.04 | console.groq.com/docs/speech-to-text |
| Groq Whisper large-v3 | `whisper-large-v3` | no | 0.111 | same |
| Fish Audio | `transcribe-1` | no | 0.36 | Aug 2026 |
| Gemini 3.8 Flash / 4 Hydrogen / 4 Carbon | via OpenRouter | prompted JSON | token-priced, < $0.01 per clip | openrouter.ai/models |
| OpenAI GPT Audio mini | via OpenRouter | prompted JSON | token-priced | openrouter.ai/models |
| Mistral Voxtral Small 24B | via OpenRouter | prompted JSON | token-priced | openrouter.ai/models |
| Whisper large-v3-turbo, local | `mlx-community/whisper-large-v3-turbo` | no | 0 | Mac mini M4 Pro |
| Parakeet TDT 0.6B v3, local | `mlx-community/parakeet-tdt-0.6b-v3` | no | 0 | Mac mini M4 Pro |
| GigaAM v2 CTC / RNN-T, local (Sber) | pip `gigaam` 0.1.0: `v2_ctc`, `v2_rnnt` | no | 0 | Mac mini M4 Pro, PyTorch CPU; Russian only |
| GigaAM v4 CTC / RNN-T, local (Sber) | GigaAM 1.0 @ `323ca698` (GitHub): `v4_ctc`, `v4_rnnt`, `e2e` head | no | 0 | Mac mini M4 Pro, PyTorch CPU; Russian + English |
| TinyASR en-ru-uk, local | [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) @ `39021c5`: `en-ru-uk.tzf` | no | 0 | Mac mini M4 Pro, CPU; Russian, English, Ukrainian (not tested) |

### Small on-device models (added 04.12.2026)

Size classes for the article: **small** = fits a phone or a smart speaker (weights up to ~600 MB,
peak memory under 1 GB); **large** = a cloud API, or open weights that want a desktop or a
server GPU (Whisper large-v3-turbo in MLX fp16, Parakeet TDT 0.6B v3 in fp32). Weights of the
small models live in `.cache/models/` (gitignored), never in the shared Hugging Face cache;
Moonshine downloads into `HF_HUB_CACHE=.cache/hf`.

| Engine id | Weights | On disk | Peak memory, 2-min clip | Languages | Runtime |
|---|---|---|---|---|---|
| `whispercpp-tiny` | `ggml-tiny.bin` | 78 MB | 349 MB | ru, en | whisper.cpp 1.9.5 (`whisper-cli`, Metal), `-mc 0` |
| `whispercpp-base` | `ggml-base.bin` | 148 MB | 457 MB | ru, en | same |
| `whispercpp-small` | `ggml-small.bin` | 488 MB | 930 MB | ru, en | same |
| `whispercpp-large-v3-turbo-q5` | `ggml-large-v3-turbo-q5_0.bin` | 574 MB | 923 MB | ru, en | same |
| `moonshine-tiny` | `UsefulSensors/moonshine` onnx/merged/tiny/float | 104 MB | 531 MB* | en only | `useful-moonshine-onnx`, CPU, 20 s pause-cut chunks |
| `moonshine-base` | same, base | 238 MB | 825 MB* | en only | same |
| `vosk-small` | `vosk-model-small-ru-0.22` / `-en-us-0.15` | 87 / 68 MB | 342 / 329 MB* | ru, en | `vosk` 0.3.44, CPU |
| `apple-speech` | system asset | not reported | system daemon | en (SpeechTranscriber), ru (DictationTranscriber) | `bench/apple_speech.swift`, macOS 26.6 |
| `mlx-whisper-large-v3-turbo` (large) | fp16 | 1.6 GB | 2.4 GB (MLX peak) | ru, en | MLX |
| `parakeet-tdt-0.6b-v3-mlx` (large) | fp32 | 2.3 GB | 3.0 GB (MLX peak) | ru, en | MLX |

\* includes the Python process (~40 MB) and onnxruntime/Kaldi.

- **whisper.cpp `-mc 0`**: with the previous window's text as prompt (the default) whisper.cpp
  skipped whole 30 s windows on dialogue — turbo-q5 kept 153 of 216 words of a Russian scene
  (32 % WER) against 210 words and 5 % with `-mc 0`. Silero VAD did not fix it and cut the
  first line of some scenes, so it is off.
- **Apple**: the new SpeechTranscriber model has no Russian on macOS 26 (30 locales, none
  Slavic); Russian falls back to DictationTranscriber, the older on-device dictation model,
  which returns no punctuation and no capitals.
- **Moonshine** has no Russian model.
- **Telegram voice-to-text** is not an on-device model: the client asks the server
  (`messages.transcribeAudio`) and the text arrives later as `updateTranscribedAudio`
  (core.telegram.org/api/transcribe). Not benchmarked.

### GigaAM (added 07.12.2026)

Sber's GigaAM was in the 2026 edition (v2 CTC and RNN-T) and was missing here at first. Both v2
models (pip `gigaam` 0.1.0, torch 2.5.1, Russian only) and the current v4 (GigaAM 1.0 from GitHub at
`323ca6982c22`, torch 2.15, Russian + English, Nov 2026) run on the Mac mini CPU. `transcribe` takes
at most ~25 s and its long-form path needs a VAD the other engines don't get, so long files go in
the same 20 s pause-cut chunks as Moonshine (`quiet_cuts`). v4 returns two heads; the `e2e` head
(punctuated, what a user sees) is scored, with the same normalisation as everything else.

| Engine id | Weights | Peak memory, 2-min clip | Real RU | Real EN | Synthetic | Video | s / 10 s |
|---|---|---|---|---|---|---|---|
| `gigaam-v2-ctc` | 444 MB | 2.6 GB | 1.6% | — | 0.0% (RU) | — | 0.33 |
| `gigaam-v2-rnnt` | 448 MB | 2.6 GB | 2.6% | — | 0.5% (RU) | — | 0.33 |
| `gigaam-v4-ctc` | 472 MB | 2.1 GB | 1.6% | 2.9% | 2.1% | 6.8% | 0.22 |
| `gigaam-v4-rnnt` | 486 MB | 2.2 GB | 2.4% | 3.2% | 2.8% | 8.4% | 0.24 |

Peak memory is `/usr/bin/time -l` of one `bench/arm/py_engine.py` process on the Russian play clip
(PyTorch on CPU, fp32). By weights GigaAM would fit the small class, by memory it does not, so the
article lists it with the large local models.

### Cohere Transcribe 2 (added 08.12.2026)

Released 07.12.2026 with open weights under Apache 2.0: `CohereLabs/cohere-transcribe-2.0` (2B) and
`CohereLabs/cohere-transcribe-2.0-nano` (450M), FastConformer encoder + Transformer decoder.
14 languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) — **no Russian**, so only the
English clips are run, like Moonshine. No diarization (the card says so), so no cpWER/DER. Word
timestamps exist, but the bench scores them only through DER, which needs speakers.

Runtime: transformers from git (`c11c14b5dd7e`, the model is not in a release yet), torch 2.15,
`AutoModelForSpeechSeq2Seq` in bf16 on the Mac mini GPU (MPS), greedy decoding, `language="en"`.
Whole files go in: the processor itself splits audio over 35 s at quiet points. Separate venv
`.venv-cohere` (Python 3.12), weights in `HF_HUB_CACHE=.cache/hf`. One run per clip; the first clip
of each engine includes MPS warm-up.

| Engine id | Weights (bf16) | Peak memory, 2-min clip | Real EN | Synthetic EN | Video | s / 10 s (real) |
|---|---|---|---|---|---|---|
| `cohere-transcribe-2` | 4.3 GB | 5.9 GB | 1.0% | 1.6% | 1.5% | 0.23 |
| `cohere-transcribe-2-nano` | 912 MB | 2.5 GB | 1.7% | 2.1% | 2.3% | 0.11 |

Peak memory is the "peak memory footprint" of `/usr/bin/time -l` around one `bench/arm/py_engine.py`
process on `en-real-01-proposal-opening` (128 s); it counts the MPS buffers, which the resident set
(0.8 GB for both) does not. By memory both are in the large local class.

```bash
uv venv --python 3.12 .venv-cohere
uv pip install --python .venv-cohere/bin/python "transformers[torch,audio] @ git+https://github.com/huggingface/transformers" httpx numpy pyannote.metrics psutil librosa
HF_HUB_CACHE=.cache/hf .venv-cohere/bin/python bench/dialogue_bench.py run --engines cohere-transcribe-2-nano,cohere-transcribe-2
```

### TinyASR (measured 27.12.2026)

[TinyASR](https://github.com/dkaraush/tinyasr) is a Rust library with INT4 models of 30–38 MiB, one per
language group. Code and weights are **GPL-3.0-or-later**, so nothing of it is in this MIT repo: the engine
calls an external program. Measured at commit `39021c5372df` with `en-ru-uk.tzf` (Russian, English,
Ukrainian; the set has no Ukrainian clips). No diarization, so no cpWER/DER. Settings: beam 4 (the library
default), 4 CPU threads, the clip's language given, no context phrases, no paragraph model.

| Engine id | Weights | Peak memory, 2-min clip | Real RU | Real EN | Synthetic | Video | s / 10 s (real) * |
|---|---|---|---|---|---|---|---|
| `tinyasr-en-ru-uk` | 38 MB | 303 MB | 5.7% | 5.3% | 1.7% | 8.4% | 0.11 |

Peak memory is the "peak memory footprint" of `/usr/bin/time -l` around one CLI process on
`ru-real-01-proposal-opening`, the highest of 5 runs on 28.12.2026. All runs on all clips:
`results/dialogues_2027/tinyasr_memory.csv`.

\* **Speed conditions differ from the other rows.** The rest of the bench was timed on 03–08.12.2026; TinyASR
on 27.12.2026 on the same Mac mini M4 Pro, with other jobs running (load average 4–10) and under `nice -n 10`.
As a control, Parakeet was run again next to it, five alternating passes each:

| Real clips, s / 10 s, 27.12.2026, background load | Median of 5 passes | Range |
|---|---|---|
| `tinyasr-en-ru-uk` (CPU) | 0.116 | 0.114–0.128 |
| `parakeet-tdt-0.6b-v3-mlx` (GPU) | 0.144 | 0.138–0.157 |

Every pass and clip with the load average: `results/dialogues_2027/tinyasr_speed_passes.csv`.

`summary.csv` holds the first TinyASR pass, like the single run of the other engines; the Parakeet row there is
still the earlier run (0.157). TinyASR's time includes starting the process and loading the model on every
clip (about 0.07 s); Parakeet is loaded before the timer starts. The TinyASR text was identical in all passes.

Three of its errors are number formatting, not hearing: it writes "18,000" for "eighteen thousand dollars",
which the shared `NUMBER_FORMS` rules do not cover. They are scored as errors, the rules were not changed.

**To reproduce:**

1. Clone `https://github.com/dkaraush/tinyasr` and check out `39021c5`. Unpack `models/en-ru-uk.tzf.gz` and
   `models/silero_vad.onnx.gz` into `.cache/models/tinyasr/` of this repo.
2. The library has no command-line program, and the wrapper used here is not published in this repo because
   it links to a GPL library. Write a small Rust binary that depends on the `tinyasr` crate and build it with
   `cargo build --release` (Rust 1.95 here). It takes the arguments
   `<model.tzf> <silero_vad.onnx> <language> <beam> <threads> <context file or -> <wav>` and should:
   load the two files with `Models::load_file`, call `set_threads`, create
   `Transcription::new(&models, language, beam)`, `push` the whole 16 kHz mono recording as `f32` samples in
   [-1, 1], call `finish`, collect the words it returns (a space before each word unless its `join` is set),
   and print one JSON line with a `text` string (or an `error` string, which fails the clip). The bench always passes `-` for the context file.
   API reference: `include/tinyasr.h` and `src/file.rs` in the TinyASR repo.
3. Put the binary at `.cache/tinyasr-cli` and run
   `python bench/dialogue_bench.py run --engines tinyasr-en-ru-uk --force`. It needs `ffmpeg`. Without `--force`
   nothing is transcribed: the committed transcripts count as cached.

**Not run, and why** — so a reader does not mistake absence for a result:

- **OpenAI `gpt-transcribe` / `gpt-4o-transcribe-diarize`** (the dedicated transcription
  endpoint; `gpt-4o-*` and `whisper-1` are deprecated, shut down 26.02.2027) — the available
  OpenAI key is rejected (401). GPT Audio mini through OpenRouter is a chat model with audio
  input, not the transcription endpoint.
- **Mistral Voxtral transcription API** (`voxtral-mini-transcribe`) — the Mistral key is rejected
  (401). Voxtral Small runs through OpenRouter in chat mode.
- **Google Chirp / Gemini API directly, Speechmatics** — no key. Gemini runs through OpenRouter.
- **Canary, local diarization (pyannote)** — need the separate torch/NeMo environment;
  left for the next run. (GigaAM was in this list until 07.12.2026, now it has rows above.)

## Cost of this run

About $1.5 in total: ≈ $0.6 OpenRouter (all LLM engines, including retries), ≈ $0.5–0.8 cloud STT
(16 engine × clip passes plus the adjudication passes), and 1 650 TTS characters inside the
ElevenLabs Creator plan.

## Cost of the filmed set

17 engines × 2 clips (1.5 min): ≈ $0.05 cloud STT + ≈ $0.05 OpenRouter, plus ≈ $0.01 of Groq to
locate the exchange in the 2 h 40 min hearing.

## Known limits

- 10 clips, 13 minutes (1.5 min of it filmed). Differences under ~1 WER point are noise; read the ranking in tiers.
- One run per clip; latency includes network from one location.
- Synthetic WER is near the floor for everyone (0–3%): clean TTS no longer separates modern
  engines on *text*. It still separates them on *speakers*.
- ElevenLabs Scribe on the synthetic set listens to its own vendor's TTS (marked ⚠ in plots).
- Real clips are read speech by volunteers, recorded per character: cleaner than a phone call,
  no overlapping speech. Real calls are harder on both WER and DER.
- LLM engines were prompted once with one prompt; their DER reflects how well they report
  timestamps, not only who they hear.
