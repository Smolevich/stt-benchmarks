"""Yandex SpeechKit async v3: the transcript is assembled from every finalRefinement chunk."""
import json
from types import SimpleNamespace

from bench.stt_landscape_bench import yandex_recognize_async


def response(payload: object = None, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload, text=text)


def refinement(text: str) -> str:
    return json.dumps({"result": {"finalRefinement": {"normalizedText": {"alternatives": [{"text": text}]}}}})


class FakeHttpx:
    """Stands in for the SpeechKit HTTP boundary: one operation, done on first poll."""

    def post(self, url: str, **kwargs: object) -> SimpleNamespace:
        return response({"id": "op-1", "done": False})

    def get(self, url: str, **kwargs: object) -> SimpleNamespace:
        if "operations" in url:
            return response({"id": "op-1", "done": True})
        partial = json.dumps({"result": {"partial": {"alternatives": [{"text": "черновик"}]}}})
        return response(text="\n".join([refinement("первая фраза"), partial, refinement("вторая фраза")]))


def test_async_joins_final_refinements_and_skips_partials():
    text = yandex_recognize_async(FakeHttpx(), "general", "ru-RU", b"ogg", {})
    assert text == "первая фраза вторая фраза"
