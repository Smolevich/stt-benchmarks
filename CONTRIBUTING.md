# Adding a model

There are far more speech-to-text models than one person can test, so this bench covers the
popular ones. If you build or maintain an STT model, cloud or open-weight, and it is missing,
a pull request is welcome. Small on-device models are just as welcome as large ones.

The current bench is the 2027 dialogue set (`bench/dialogue_bench.py`, method in
[docs/dialogues-2027.md](docs/dialogues-2027.md)). New models go there.

## 1. Write an adapter

An engine is a callable `(path, language) -> Transcript` in
[`bench/dialogue_engines.py`](bench/dialogue_engines.py), registered with an `Engine` row:

```python
def my_model(model: str) -> Callable[[str, str], Transcript]:
    import my_sdk  # heavy imports inside the factory, so other runs don't need them

    loaded = my_sdk.load(model)  # load once, outside the timed call

    def run(path: str, language: str) -> Transcript:
        return Transcript(loaded.transcribe(path, language=language))

    return run


register(Engine("my-model-v1", "My Model v1", "My Company", "local", "my-model-v1", False, 0.0,
                "local, <hardware>", languages=("ru", "en")), my_model)
```

- `kind`: `cloud`, `local` or `llm`. A cloud engine names its API key in `requires_env`, and
  `usd_per_hour` is the public list price for pre-recorded audio, with its source in `price_note`.
- If the model returns speakers, fill `Transcript.words` with `Word(text, start, end, speaker)` and
  set `diarized=True`: cpWER and DER are then scored too.
- If it only takes short audio, cut long files the way Moonshine and GigaAM do (`quiet_cuts`,
  pause-cut chunks of up to 20 s), rather than dropping the tail.
- Don't change the text normalisation or the references: every model is scored by the same rules.

## 2. Run it by the protocol

```bash
python bench/dialogue_bench.py run --engines my-model-v1
python bench/dialogue_bench.py score
python -m pytest tests/
```

`run` caches one JSON per clip in `results/dialogues_2027/raw/<engine>/`; `score` rebuilds
`per_clip.csv` and `summary.csv` from the cache without calling any API. Run on all clips of the
languages the model supports, with default decoding settings (if you change one, say which and why).

For a small model that should run on a device, the ARM board scripts in [bench/arm/](bench/arm/)
measure speed, peak memory and WER on a Raspberry Pi class board.

## 3. What to include in the pull request

- the adapter and its `register(...)` line;
- the raw transcripts in `results/dialogues_2027/raw/<engine>/` and the regenerated
  `per_clip.csv` / `summary.csv`;
- in the PR description: model version or API model id, where the weights come from (link and
  licence), hardware the local numbers come from, the date of the run, and anything non-default.

Local speed numbers depend on the hardware, so the PR has to say what they were measured on.
Questions are welcome in an issue before you start.
