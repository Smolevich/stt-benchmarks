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
