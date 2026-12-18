"""Yandex SpeechKit runner: async v3 transcript assembly, operation errors, routing, language."""
import json
from types import SimpleNamespace

import pytest

from bench.stt_landscape_bench import yandex_language, yandex_recognize_async, yandex_route


def response(payload: object = None, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload, text=text)


def final(index: int, text: str) -> str:
    return json.dumps({"result": {"final": {"alternatives": [{"text": text}]}, "audioCursors": {"finalIndex": str(index)}}})


def refinement(index: int, text: str) -> str:
    return json.dumps(
        {"result": {"finalRefinement": {"finalIndex": str(index), "normalizedText": {"alternatives": [{"text": text}]}}}}
    )


def partial(text: str) -> str:
    return json.dumps({"result": {"partial": {"alternatives": [{"text": text}]}}})


class FakeHttpx:
    """Stands in for the SpeechKit HTTP boundary: one operation, done on first poll."""

    def __init__(self, operation: dict, result_lines: list[str]) -> None:
        self.operation = operation
        self.result_lines = result_lines
        self.result_requested = False

    def post(self, url: str, **kwargs: object) -> SimpleNamespace:
        return response({"id": "op-1", "done": False})

    def get(self, url: str, **kwargs: object) -> SimpleNamespace:
        if "operations" in url:
            return response(self.operation)
        self.result_requested = True
        return response(text="\n".join(self.result_lines))


def test_async_uses_refinement_when_present_else_final_and_skips_partials():
    lines = [
        partial("перв"),
        final(0, "первая фраза"),
        refinement(0, "Первая фраза."),
        partial("втор"),
        final(1, "вторая фраза"),
        final(2, "третья фраза"),
        refinement(2, "Третья фраза."),
    ]
    http = FakeHttpx({"id": "op-1", "done": True}, lines)
    assert yandex_recognize_async(http, "general", "ru-RU", b"ogg", {}) == "Первая фраза. вторая фраза Третья фраза."


def test_async_no_speech_is_an_empty_transcript():
    http = FakeHttpx({"id": "op-1", "done": True}, [])
    assert yandex_recognize_async(http, "general", "ru-RU", b"ogg", {}) == ""


def test_async_failed_operation_raises_without_fetching_result():
    http = FakeHttpx({"id": "op-1", "done": True, "error": {"code": 3, "message": "bad audio"}}, [final(0, "x")])
    with pytest.raises(RuntimeError, match="bad audio"):
        yandex_recognize_async(http, "general", "ru-RU", b"ogg", {})
    assert not http.result_requested


@pytest.mark.parametrize(
    ("duration_s", "route"),
    [(29.5, "sync"), (29.51, "async"), (5.0, "sync"), (None, "async")],
)
def test_route_by_duration(duration_s, route):
    assert yandex_route(duration_s) == route


def test_unknown_language_is_rejected():
    with pytest.raises(ValueError):
        yandex_language("hy")
