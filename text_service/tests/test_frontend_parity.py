"""Item 1: every text-derived synthesis input tensor equals the AivisSpeech Engine's (fixture from
tools/dump_engine_inputs.py + tools/check_parity.py: 126 sentences with the ノーマル style, plus one sentence per style)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

KEYS = ["phonemes", "tones", "languages", "word2ph", "bert_input_ids"]  # style_vec: the synthesis service's test
_z = np.load(Path(__file__).parent / "data" / "parity_expected.npz")
LABELS = sorted(json.loads(str(_z["__texts__"])))


def test_fixture_covers_the_parity_set() -> None:
    sentences = json.loads((Path(__file__).parent / "data" / "parity_sentences.json").read_text(encoding="utf-8"))
    assert len(sentences) >= 100
    assert set(sentences) <= set(LABELS)


@pytest.mark.parametrize("label", LABELS)
def test_inputs_identical_to_engine(label: str, frontend, expected) -> None:
    exp = expected[label]
    got = frontend(str(exp["text"]))
    for k in KEYS:
        a, b = getattr(got, k), exp[k]
        assert a.dtype == b.dtype and a.shape == b.shape, (k, a.shape, b.shape)
        np.testing.assert_array_equal(a, b, err_msg=k)
    assert got.phonemes.size == got.word2ph.sum() and got.bert_input_ids.size == got.word2ph.size
