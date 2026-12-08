import json
import wave

import pytest

from bench.arm.score_run import (
    RunError,
    parse_gnu_time,
    parse_whisper_timings,
    score_run_dir,
    summarize,
    transcript_text,
    word_errors,
)
from bench.dialogue_bench import align_number_forms, normalize
from bench.wer_eval import compute_wer

WHISPER_LOG = """
whisper_print_timings:     load time =   812.40 ms
whisper_print_timings:     fallbacks =   0 p /   0 h
whisper_print_timings:      mel time =    95.10 ms
whisper_print_timings:    encode time = 20345.00 ms
whisper_print_timings:    total time = 31212.40 ms
"""

GNU_TIME = """
\tCommand being timed: "whisper-cli -m ggml-base.bin"
\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02.50
\tMaximum resident set size (kbytes): 467968
\tExit status: 0
"""


def test_recognition_time_excludes_model_load():
    assert parse_whisper_timings(WHISPER_LOG) == pytest.approx({"load_s": 0.8124, "recognize_s": 30.4})


def test_missing_whisper_timings_is_an_error_not_zero():
    with pytest.raises(RunError):
        parse_whisper_timings("whisper_print_timings:     load time =   812.40 ms\n")


def test_peak_rss_and_wall_time_from_gnu_time():
    assert parse_gnu_time(GNU_TIME) == {"peak_rss_mib": 457.0, "wall_s": 62.5, "exit_status": 0}


def test_busybox_time_report_is_rejected():
    with pytest.raises(RunError):
        parse_gnu_time("real 0m 1.00s\nuser 0m 0.90s\nsys 0m 0.05s\n")


def test_transcript_lines_join_like_the_bench_engine():
    assert transcript_text("\n Голубушка, кого вижу!\n\n Иван Васильевич!\n") == "Голубушка, кого вижу! Иван Васильевич!"


def test_board_wer_equals_dialogue_bench_wer():
    ref = "Мне недороги эти Лужки. Там всего пять десятин, и стоят они каких-нибудь триста рублей."
    hyp = "Мне не дороги эти лужки, там всего 5 десятин и стоят они каких нибудь 300 рублей"
    normalized_hyp = normalize(hyp)
    expected = compute_wer(align_number_forms(normalize(ref), normalized_hyp), normalized_hyp)
    errors, ref_words = word_errors(ref, hyp)
    assert errors / ref_words == pytest.approx(expected)


def row(rep: int, rtf: float, wer: float, rss: float = 450.0) -> dict:
    return {"model": "base", "clip": "ru-clip", "language": "ru", "threads": 4, "repetition": rep,
            "load_s": 1.0, "recognize_s": rtf * 100, "rtf": rtf, "wall_s": rtf * 100 + 1,
            "peak_rss_mib": rss, "wer_pct": wer}


def test_summary_reports_median_rtf_over_repetitions():
    summary = summarize([row(1, 0.9, 20.0), row(2, 0.5, 20.0), row(3, 0.6, 20.0)])
    assert summary[0]["rtf"] == 0.6


def test_summary_flags_wer_that_differs_between_repetitions():
    summary = summarize([row(1, 0.5, 20.0), row(2, 0.5, 21.0)])
    assert summary[0]["wer_varies"] is True


def test_summary_reports_max_rss_next_to_median():
    summary = summarize([row(1, 0.5, 20.0, 450.0), row(2, 0.5, 20.0, 470.0), row(3, 0.5, 20.0, 460.0)])
    assert (summary[0]["peak_rss_mib"], summary[0]["peak_rss_mib_max"]) == (460.0, 470.0)


def test_rss_is_kbytes_converted_to_mib():
    assert parse_gnu_time(GNU_TIME.replace("467968", "1048576"))["peak_rss_mib"] == 1024.0


def test_python_engine_run_is_timed_from_its_own_timings_file(tmp_path):
    wav = tmp_path / "clip.wav"
    with wave.open(str(wav), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16000)
        audio.writeframes(b"\0\0" * 16000 * 10)
    (tmp_path / "meta.json").write_text(json.dumps({
        "model": "vosk-small", "clip": "en-clip", "language": "en", "repetition": 1, "threads": 4, "wav": str(wav)}))
    (tmp_path / "time.txt").write_text(GNU_TIME)
    (tmp_path / "timings.json").write_text(json.dumps({"load_s": 2.0, "recognize_s": 5.0}))
    (tmp_path / "transcript.txt").write_text("hello world\n")
    scored = score_run_dir(tmp_path, {"text": "hello world"})
    assert (scored["load_s"], scored["rtf"], scored["wer_pct"]) == (2.0, 0.5, 0.0)
