from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp.japanese.g2p_utils import phone_tone2kata_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import LANGUAGE_TONE_START_MAP, SYMBOLS

from text_service.accent import compose_hooks, make_prosody_hook
from text_service.reading import GinzaToken, make_hook, parse_response

DATA_DIR = Path(__file__).parent / "data"
CASES: list[dict[str, Any]] = json.loads((DATA_DIR / "prosody_benchmark.json").read_text(encoding="utf-8"))
GINZA_RESPONSES: dict[str, Any] = json.loads((DATA_DIR / "ginza_responses.json").read_text(encoding="utf-8"))
_JP_TONE_OFFSET = LANGUAGE_TONE_START_MAP[Languages.JP]


def _case_tokens(case: dict[str, Any]) -> list[GinzaToken] | None:
    src = case.get("ginza_source")
    if src is None:
        return None
    if src == "recorded":
        return parse_response(GINZA_RESPONSES[normalize_text(case["text"])])
    if src == "synthetic":
        return [GinzaToken(s, r, p) for s, r, p in case["ginza_tokens"]]
    raise ValueError(f"Unknown ginza_source: {src!r}")


def _mora_tone_str(inp) -> str:
    phones = [SYMBOLS[i] for i in inp.phonemes[1::2]]
    tones = [int(t) - _JP_TONE_OFFSET for t in inp.tones[1::2]]
    return " ".join(f"{k}:{t}" for k, t in phone_tone2kata_tone(list(zip(phones, tones, strict=True))))


def test_benchmark_has_at_least_50_cases_and_all_categories() -> None:
    assert len(CASES) >= 50
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate benchmark case IDs"
    assert all(isinstance(c.get("source"), str) and c["source"].strip() for c in CASES), (
        "every benchmark case must cite an authoritative source"
    )
    cats = {c["category"] for c in CASES}
    assert cats == {
        "minimal_pair_nouns",
        "ginza_homographs_counters",
        "verb_auxiliary_chains",
        "compounds_and_nouns",
        "paragraphs_no_regression",
    }


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_prosody_benchmark_case(frontend, case: dict[str, Any]) -> None:
    text = case["text"]
    toks = _case_tokens(case)
    reading_hook = make_hook(normalize_text(text), toks) if toks is not None else None
    hook = compose_hooks(reading_hook, make_prosody_hook())
    got = _mora_tone_str(frontend(text, njd_hook=hook))
    for check in case["checks"]:
        expected = check["expected"]
        assert expected in got, f"[{case['id']}] {check['desc']}: expected {expected!r} in {got!r}"
