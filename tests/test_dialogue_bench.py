"""Scoring rules of the 2027 dialogue bench."""
from bench.align_references import interpolate, turn_segments
from bench.dialogue_bench import align_number_forms, cp_wer, normalize
from bench.dialogue_engines import Word, parse_llm_turns, turns_to_transcript

TURNS = [("A", "hello there"), ("B", "good morning"), ("A", "how are you")]


def words(*items: tuple[str, str]) -> list[Word]:
    return [Word(text, float(i), float(i) + 0.5, speaker) for i, (speaker, text) in enumerate(items)]


def test_cpwer_ignores_speaker_label_names():
    hyp = words(("x", "hello"), ("x", "there"), ("y", "good"), ("y", "morning"), ("x", "how"), ("x", "are"), ("x", "you"))
    assert cp_wer(TURNS, hyp, "hello there good morning how are you") == 0.0


def test_cpwer_charges_words_given_to_the_wrong_speaker():
    hyp = words(("x", "hello"), ("x", "there"), ("x", "good"), ("x", "morning"), ("x", "how"), ("x", "are"), ("x", "you"))
    # One speaker for everything: B's two words are deleted from B and inserted into A.
    assert cp_wer(TURNS, hyp, "hello there good morning how are you") == 4 / 7


def test_spoken_number_matches_digits_the_engine_wrote():
    ref = normalize("Квартира сто двенадцать, третий подъезд.")
    hyp = normalize("Квартира 112, третий подъезд.")
    assert align_number_forms(ref, hyp) == hyp


def test_wrong_number_still_counts_as_error():
    ref = normalize("Квартира сто двенадцать.")
    hyp = normalize("Квартира 113.")
    assert align_number_forms(ref, hyp) == ref


def test_british_spelling_is_not_an_error():
    assert normalize("Honoured neighbours") == normalize("honored neighbors")


def test_llm_reply_with_code_fence_is_parsed():
    reply = 'Here you go:\n```json\n[{"speaker": "S1", "start": 0, "end": 2, "text": "Hi there"}]\n```'
    assert [t["text"] for t in parse_llm_turns(reply)] == ["Hi there"]


def test_llm_turn_span_is_spread_over_its_words():
    transcript = turns_to_transcript([{"speaker": "S1", "start": 0, "end": 2, "text": "a b"}])
    assert [(w.start, w.end) for w in transcript.words] == [(0.0, 1.0), (1.0, 2.0)]


def test_unmatched_words_are_interpolated_between_neighbours():
    assert interpolate([(0.0, 1.0), None, None, (3.0, 4.0)]) == [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]


def test_long_pause_inside_a_turn_splits_the_segment():
    aligned = [{"start": 0.0, "end": 0.5}, {"start": 2.0, "end": 2.5}]
    segments = turn_segments([["A", "one two"]], aligned)
    assert [(s["start"], s["end"]) for s in segments] == [(0.0, 0.5), (2.0, 2.5)]


def test_hesitation_sounds_are_not_scored():
    # Spontaneous speech: the hearing record drops "um/uh", engines keep them.
    assert normalize("Um, would you be qualified, uh, to") == normalize("Would you be qualified to")


def test_filmed_clips_are_pooled_apart_from_read_speech():
    from bench.dialogue_bench import summarize
    base = {"engine": "elevenlabs-scribe-v3", "language": "en", "synthetic": False, "duration_s": 10.0,
            "ref_words": 10, "cer_pct": 0.0, "elapsed_s": 1.0, "cpwer_pct": None, "der_pct": None}
    rows = [{**base, "group": "real", "word_errors": 0}, {**base, "group": "video", "word_errors": 5}]
    real = [r for r in summarize(rows) if r["data"] == "real" and r["language"] == "all"]
    assert real[0]["wer_pct"] == 0.0


def test_article_export_paints_a_merged_voice_in_one_colour():
    from bench.export_article_clips import align, hypothesis_words, map_labels, reference_words
    ref = reference_words([["A", "hello there"], ["B", "good morning"], ["A", "how are you"]])
    hyp = hypothesis_words([{"text": t, "start": float(i), "end": i + 0.5, "speaker": "x"}
                            for i, t in enumerate("hello there good morning how are you".split())])
    owner = map_labels(ref, hyp, align([w["norm"] for w in ref], [w["norm"] for w in hyp]))
    assert owner == {"x": "A"}
