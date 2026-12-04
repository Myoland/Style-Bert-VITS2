from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp.japanese.g2p_utils import phone_tone2kata_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.japanese.pyopenjtalk_worker import run_frontend
from style_bert_vits2.nlp.symbols import LANGUAGE_TONE_START_MAP, SYMBOLS

from text_service.accent import (
    apply_prosody,
    compose_hooks,
    get_default_lexicon,
    make_prosody_hook,
)
from text_service.app import create_app
from text_service.config import Settings


def _client(settings, **overrides):
    return TestClient(create_app(replace(settings, **overrides)))


_JP_TONE_OFFSET = LANGUAGE_TONE_START_MAP[Languages.JP]


def _final_mora_tones(inp, add_blank: bool = True) -> list[tuple[str, int]]:
    phones = [SYMBOLS[i] for i in (inp.phonemes[1::2] if add_blank else inp.phonemes)]
    tones = [(int(t) - _JP_TONE_OFFSET) for t in (inp.tones[1::2] if add_blank else inp.tones)]
    return phone_tone2kata_tone(list(zip(phones, tones, strict=True)))


def _fmt(mora_tones: list[tuple[str, int]]) -> str:
    return " ".join(f"{k}:{t}" for k, t in mora_tones)


def test_default_lexicon_loads_and_covers_kanjium() -> None:
    lex = get_default_lexicon()
    assert len(lex) >= 120_000
    assert lex.lookup("雨", "アメ") == 1
    assert lex.lookup("飴", "アメ") == 0
    assert lex.lookup("箸", "ハシ") == 1
    assert lex.lookup("橋", "ハシ") == 2
    assert lex.lookup("端", "ハシ") == 0
    assert lex.lookup("あ", "ア") == 1
    assert lex.lookup("ああ", "アア") == 0
    assert lex.lookup("2時", "ニジ") == 1
    assert lex.lookup("２時", "ニジ") == 1
    assert lex.lookup("10日", "トオカ") == 0
    assert lex.lookup("2つ", "フタツ", pos="副詞,一般") == 0
    assert lex.lookup("2つ", "フタツ", pos="名詞,一般") == 3
    assert lex.lookup("２つ", "フタツ", pos="名詞,一般") == 3


@pytest.mark.parametrize(
    "surface,reading,expected",
    [
        ("十分", "ジュップン", 1),
        ("10分", "ジュップン", 1),
        ("１０分", "ジュップン", 1),
        ("3分", "サンプン", 1),
        ("7分", "ナナフン", 2),
        ("20分", "ニジュップン", 2),
        ("15分", "ジュウゴフン", 3),
        ("一行", "イチギョウ", 2),
        ("何分", "ナンブン", 1),
        ("何分", "ナンプン", 1),
        ("二時", "ニジ", 1),
        ("三階", "サンガイ", 0),
        ("二本", "ニホン", 1),
        ("八冊", "ハッサツ", 3),
        ("三人", "サンニン", 3),
    ],
)
def test_numeral_counter_phonology(surface: str, reading: str, expected: int) -> None:
    assert get_default_lexicon().lookup(surface, reading) == expected


def test_apply_prosody_does_not_mutate_input_nodes(frontend) -> None:
    norm = normalize_text("朝ご飯を食べた。")
    njd = run_frontend(norm)
    before = [dict(n) for n in njd]
    after = apply_prosody(norm, njd)
    assert njd == before
    assert after != before


@pytest.mark.parametrize(
    "text,expected_seq",
    [
        # Auxiliary verbs follow Tokyo standard merging (no artificial split/re-rise)
        ("遅れてしまった。", "オ:0 ク:1 レ:1 テ:1 シ:1 マ:1 ッ:1 タ:1 .:0"),
        ("忘れてしまった。", "ワ:0 ス:1 レ:1 テ:1 シ:1 マ:1 ッ:1 タ:1 .:0"),
        ("持っていきましょう。", "モ:1 ッ:0 テ:0 イ:0 キ:0 マ:0 ショ:0 オ:0 .:0"),
        ("泳いでいました。", "オ:0 ヨ:1 イ:0 デ:0 イ:0 マ:0 シ:0 タ:0 .:0"),
        ("食べてしまった。", "タ:1 ベ:0 テ:0 シ:0 マ:0 ッ:0 タ:0 .:0"),
        ("食べてみる。", "タ:1 ベ:0 テ:0 ミ:0 ル:0 .:0"),
        ("書いておく。", "カ:1 イ:0 テ:0 オ:0 ク:0 .:0"),
        ("降ってきた。", "フ:1 ッ:0 テ:0 キ:0 タ:0 .:0"),
        ("書いてある。", "カ:1 イ:0 テ:0 ア:0 ル:0 .:0"),
        # Kanjium compound and standalone noun repairs
        ("朝ご飯を食べた。", "ア:0 サ:1 ゴ:1 ハ:0 ン:0 オ:0 タ:1 ベ:0 タ:0 .:0"),
        ("昼ご飯を食べた。", "ヒ:0 ル:1 ゴ:1 ハ:0 ン:0 オ:0 タ:1 ベ:0 タ:0 .:0"),
        ("晩ご飯を食べた。", "バ:0 ン:1 ゴ:1 ハ:0 ン:0 オ:0 タ:1 ベ:0 タ:0 .:0"),
        ("読み方を教える。", "ヨ:0 ミ:1 カ:1 タ:0 オ:0 オ:0 シ:1 エ:1 ル:1 .:0"),
        ("美術館に行く。", "ビ:0 ジュ:1 ツ:1 カ:0 ン:0 ニ:0 イ:0 ク:1 .:0"),
        (
            "昨日、友達と映画を見に行きました。",
            "キ:0 ノ:1 オ:0 ,:0 ト:0 モ:1 ダ:1 チ:1 ト:1 エ:1 エ:0 ガ:0 オ:0 ミ:1 ニ:0 イ:0 キ:1 マ:1 シ:0 タ:0 .:0",
        ),
    ],
)
def test_prosody_hook_repairs_compounds_and_preserves_aux_chains(frontend, text: str, expected_seq: str) -> None:
    inp = frontend(text, njd_hook=make_prosody_hook())
    assert _fmt(_final_mora_tones(inp)) == expected_seq


def test_prosody_guards_preserve_particle_chains_and_medium_parity(frontend, expected) -> None:
    exp = expected["medium"]
    got = frontend(str(exp["text"]), njd_hook=make_prosody_hook())
    for k in ("phonemes", "tones", "languages", "word2ph", "bert_input_ids"):
        np.testing.assert_array_equal(getattr(got, k), exp[k], err_msg=k)

    for text, prefix in [
        ("書類にはR6.4.1と記入してください。", "ショ:0 ル:1 イ:1 ニ:1 ワ:0"),
        ("月末には、グラフで確認できます。", "ゲ:0 ツ:1 マ:1 ツ:1 ニ:1 ワ:0"),
    ]:
        got_seq = _fmt(_final_mora_tones(frontend(text, njd_hook=make_prosody_hook())))
        assert got_seq.startswith(prefix), (text, got_seq)

    njd_no = run_frontend(normalize_text("橋の上"))
    njd_no[0]["acc"] = 0
    fixed_no = apply_prosody("橋の", njd_no[:2])
    assert fixed_no[0]["acc"] == 0

    njd_wo = run_frontend(normalize_text("橋を渡る"))
    njd_wo[0]["acc"] = 0
    fixed_wo = apply_prosody("橋を渡る", njd_wo)
    assert fixed_wo[0]["acc"] == 2


def test_compose_hooks_order() -> None:
    calls: list[str] = []

    def h1(t: str, njd: list[dict]) -> list[dict]:
        calls.append("h1")
        return njd

    def h2(t: str, njd: list[dict]) -> list[dict]:
        calls.append("h2")
        return njd

    assert compose_hooks(None, None) is None
    assert compose_hooks(None, h1) is h1
    both = compose_hooks(h1, None, h2)
    assert both is not None
    both("テスト", [])
    assert calls == ["h1", "h2"]


def test_api_prosody_default_and_toggle(settings) -> None:
    text = "朝ご飯を食べた。"
    with _client(settings) as c:
        on = c.post("/analyze", json={"text": text})
        assert on.status_code == 200
        body_on = on.json()
        assert body_on["prosody_correction"] == "applied"

        off = c.post("/analyze", json={"text": text, "prosody_correction": False})
        assert off.status_code == 200
        body_off = off.json()
        assert body_off["prosody_correction"] == "off"
        assert body_on["chunks"][0]["tones"] != body_off["chunks"][0]["tones"]

    with _client(settings, prosody_default=False) as c:
        r = c.post("/analyze", json={"text": text})
        assert r.status_code == 200 and r.json()["prosody_correction"] == "off"


def test_prosody_default_env_is_on(monkeypatch) -> None:
    monkeypatch.delenv("TEXT_SERVICE_PROSODY_DEFAULT", raising=False)
    assert Settings().prosody_default is True
