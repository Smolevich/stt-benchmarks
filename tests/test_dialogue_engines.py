"""Engine adapters of the dialogue bench that parse the output of an external program."""
import pytest

from bench.dialogue_engines import tinyasr_text


def test_tinyasr_text_is_unescaped_from_the_json_line():
    stdout = '{"file":"a.wav","load":0.1,"decode":0.5,"text":"Он сказал: \\"да\\".\\nHello, world."}\n'
    assert tinyasr_text(stdout) == 'Он сказал: "да".\nHello, world.'


def test_tinyasr_without_output_is_an_error_not_an_empty_transcript():
    with pytest.raises(ValueError):
        tinyasr_text("")


def test_tinyasr_null_text_is_an_error_not_the_word_none():
    with pytest.raises(ValueError, match="NoneType"):
        tinyasr_text('{"text":null}')


def test_tinyasr_reported_error_is_not_an_empty_transcript():
    with pytest.raises(ValueError, match="decoder failed"):
        tinyasr_text('{"error":"decoder failed","text":""}')
