"""The HTTP API (FastAPI TestClient): chunks, splitting, request checks, GiNZA fallback."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from text_service.app import create_app
from text_service.config import Settings


def _client(settings, **overrides):
    return TestClient(create_app(replace(settings, **overrides)))


def test_health_and_analyze(settings, frontend) -> None:
    text = "今日はいい天気ですね。"
    with _client(settings) as c:
        assert c.get("/health").json()["status"] == "ok"
        r = c.post("/analyze", json={"text": text})
        assert r.status_code == 200
        body = r.json()
        assert body["reading_correction"] == "off" and body["reading_fixes"] == 0
        [chunk] = body["chunks"]
        want = frontend(text)
        for k in ("phonemes", "tones", "languages", "word2ph", "bert_input_ids"):
            np.testing.assert_array_equal(np.asarray(chunk[k], np.int64), getattr(want, k), err_msg=k)
        assert chunk["text"] == text and chunk["norm_text"] == want.norm_text


def test_engine_parity_over_http(settings, expected) -> None:
    exp = expected["medium"]
    with _client(settings) as c:
        [chunk] = c.post("/analyze", json={"text": str(exp["text"])}).json()["chunks"]
    for k in ("phonemes", "tones", "languages", "word2ph", "bert_input_ids"):
        np.testing.assert_array_equal(np.asarray(chunk[k], np.int64), exp[k], err_msg=k)


def test_long_text_is_split_on_sentence_boundaries(settings) -> None:
    text = "今日は朝から雨が降っています。午後には止むそうですが、念のため傘を持って出かけましょう。夜は少し冷え込みます。"
    with _client(settings) as c:
        chunks = c.post("/analyze", json={"text": text, "max_phonemes": 120}).json()["chunks"]
        assert len(chunks) >= 2 and all(len(ch["phonemes"]) <= 120 for ch in chunks)
        assert "".join(ch["text"] for ch in chunks) == text
        assert len(c.post("/analyze", json={"text": text}).json()["chunks"]) == 1  # default budget: one call


def test_add_blank(settings) -> None:
    with _client(settings) as c:
        [a] = c.post("/analyze", json={"text": "テストです。"}).json()["chunks"]
        [b] = c.post("/analyze", json={"text": "テストです。", "add_blank": False}).json()["chunks"]
    assert len(a["phonemes"]) == 2 * len(b["phonemes"]) + 1 and a["phonemes"][1::2] == b["phonemes"]


@pytest.mark.parametrize("body,code", [
    ({"text": ""}, 422),
    ({"text": "   "}, 422),
    ({"text": "あ" * 1001}, 413),
    ({"text": "テスト", "max_phonemes": 0}, 422),
    ({}, 422),
])
def test_rejects_bad_requests(settings, body, code) -> None:
    with _client(settings) as c:
        assert c.post("/analyze", json=body).status_code == code


def test_ginza_down_falls_back_to_openjtalk(settings, caplog) -> None:
    # nothing listens on this port: the request still succeeds with OpenJTalk readings, and the fallback is logged
    with _client(settings, ginza_url="http://127.0.0.1:9", ginza_timeout_s=0.5) as c:
        with caplog.at_level("WARNING", logger="text_service"):
            r = c.post("/analyze", json={"text": "今日は人気の店に行った。", "reading_correction": True})
        assert r.status_code == 200 and r.json()["reading_correction"] == "fallback"
        assert any("ginza-server unavailable" in m for m in caplog.messages)
        assert c.get("/health").json()["ginza"].startswith("unreachable")
        # flag off: GiNZA is not asked
        assert c.post("/analyze", json={"text": "テスト", "reading_correction": False}).json()[
            "reading_correction"] == "off"


def test_reading_correction_default_follows_ginza_config(settings, caplog) -> None:
    # no ginza-server configured: off, and nothing is logged as a failure
    with _client(settings, ginza_url="", ginza_default=True) as c:
        with caplog.at_level("WARNING", logger="text_service"):
            assert c.post("/analyze", json={"text": "テスト"}).json()["reading_correction"] == "off"
        assert not caplog.messages
    # ginza-server configured: the request that does not say is corrected (GiNZA is asked; here it is down)
    with _client(settings, ginza_url="http://127.0.0.1:9", ginza_timeout_s=0.5, ginza_default=True) as c:
        assert c.post("/analyze", json={"text": "テスト"}).json()["reading_correction"] == "fallback"
    # GINZA_DEFAULT=0: off unless the request asks
    with _client(settings, ginza_url="http://127.0.0.1:9", ginza_timeout_s=0.5, ginza_default=False) as c:
        assert c.post("/analyze", json={"text": "テスト"}).json()["reading_correction"] == "off"


def test_ginza_default_env_is_on(monkeypatch) -> None:
    monkeypatch.delenv("TEXT_SERVICE_GINZA_DEFAULT", raising=False)
    assert Settings().ginza_default is True
