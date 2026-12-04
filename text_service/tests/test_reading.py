"""Item 4: GiNZA reading correction of OpenJTalk's NJD features (recorded ginza-server responses, so no server is
needed; recorded for ginza_text() of each normalized sentence from ginza-server 9299ba9, image as built, and from
4b66417 (PR #10, reading head v3.1) for the sentences with quotes and with 何分, whose split rule 何 + 分 is new there).
Red -> green: each sentence below is misread by OpenJTalk alone and read right after the correction."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyopenjtalk
import pytest
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.japanese.pyopenjtalk_worker import run_frontend

from text_service.reading import correct_njd, ginza_text, make_hook, njd_spans, parse_response, sound, sounds_contain

RESPONSES = json.loads((Path(__file__).parent / "data" / "ginza_responses.json").read_text(encoding="utf-8"))


def tokens(text: str):
    return parse_response(RESPONSES[normalize_text(text)])


def heard(text: str, njd: list[dict], surface: str) -> str:
    """The pron of the NJD nodes overlapping `surface`."""
    norm = normalize_text(text)
    k = norm.find(surface)
    return "".join(n["pron"] for n, (a, b) in zip(njd, njd_spans(njd, norm)) if a < k + len(surface) and b > k)


@pytest.mark.parametrize("a,b", [
    ("セーブツ", "セイブツ"),  # OpenJTalk's ー vs the written long vowel
    ("ケーイ", "ケイイ"),  # one long vowel, then a separate イ
    ("サントー", "サントウ"),
    ("ハッサツ’", "ハッサツ"),  # devoicing mark
    ("ミカズキ", "ミカヅキ"),  # same-sounding kana
    ("ジョーズ", "ジョウズ"),
])
def test_sound_same(a: str, b: str) -> None:
    assert sound(a) == sound(b)


@pytest.mark.parametrize("a,b", [("オバサン", "オバーサン"), ("ニンキ", "ヒトケ"), ("ジュウブン", "ジュップン"),
                                 ("サンカイ", "サンガイ"), ("イチガツ", "イチツキ")])
def test_sound_different(a: str, b: str) -> None:
    assert sound(a) != sound(b)


def test_sounds_contain() -> None:
    assert sounds_contain("セーブツノ", "セイブツ")
    assert sounds_contain("ヤマノウエ", "ウエ")  # the word before (ノ) does not turn ウエ into オエ
    assert not sounds_contain("ジューブン", "ジュップン")
    assert not sounds_contain("シカノカク", "ツノ")


def test_njd_spans_over_rewritten_strings() -> None:
    norm = normalize_text("売上は12.5%増えた。彼は「また明日ね」と言った。")
    njd = run_frontend(norm)
    got = [(n["string"], norm[a:b]) for n, (a, b) in zip(njd, njd_spans(njd, norm))]
    assert ("十", "12") in got and ("二", "") in got  # digits rewritten: one block, no boundary inside
    assert ("’", "'") in got and ("明日", "明日") in got and ("増え", "増え") in got


def test_ginza_text() -> None:
    norm = normalize_text("今日の日本経済を支えているのは中小企業だ。売上は12.5%増えた!本当?")
    g = ginza_text(norm)
    assert len(g) == len(norm)  # offsets are shared with the text OpenJTalk reads
    assert g.endswith("だ。売上は12.5パーセント増えた！本当？")
    # the normalizer writes every bracket and quote mark as '; GiNZA gets 「 / 」 in turn, apostrophes stay
    assert ginza_text(normalize_text("「上手」と(下手)は")) == "「上手」と「下手」は"
    assert ginza_text("'Rock'n'roll' と don't") == "「Rock'n'roll」 と don't"


@pytest.mark.parametrize("text,surface,expected", [
    ("人気のない道を一人で歩くのは危ない。", "人気", "ヒトケ"),
    ("役者が舞台の上手から登場した。", "上手", "カミテ"),
    ("朝の市場で新鮮な魚を買った。", "市場", "イチバ"),
    ("最近白髪が増えてきた。", "白髪", "シラガ"),
    # one GiNZA token; GiNZA reads キョウ when it gets the ASCII "." of the normalized text, コンニチ with "。"
    ("今日の日本経済を支えているのは中小企業だ。", "今日", "コンニチ"),
    ("鹿の角が落ちていた。", "角", "ツノ"),  # one GiNZA token 鹿の角 over three OpenJTalk words
    # numeral + counter, one other OpenJTalk word (十分 ジュウブン, 一行 イッコウ, 三階 サンカイ)
    ("バスで十分ほど行くと海が見える。", "十分", "ジュップン"),
    ("この一行だけ読んでください。", "一行", "イチギョウ"),
    ("三階の会議室へどうぞ。", "三階", "サンガイ"),
    # OpenJTalk writes the quote ' as ’: aligned since difflib maps rewritten node strings
    ("この単語は、動詞の「て形」に「いる」をつけて、進行中の動作を表します。", "て形", "テケイ"),
    # 何 + 分 split by GiNZA, read as a pair (rule 2c); OpenJTalk one word ナンフン, or split 何+分 too
    ("何分お待ちすればよいですか。", "何分", "ナンプン"),
    ("何分にも初めてのことですので。", "何分", "ナニブン"),
    ("何分の一ですか。", "何分", "ナンブン"),
])
def test_red_green(frontend, text: str, surface: str, expected: str) -> None:
    norm = normalize_text(text)
    njd = run_frontend(norm)
    assert not sounds_contain(heard(text, njd, surface), expected)  # red: OpenJTalk alone
    fixed, fixes = correct_njd(norm, njd, tokens(text))
    assert sounds_contain(heard(text, fixed, surface), expected)  # green: with GiNZA's reading
    fix = next(f for f in fixes if surface in f.surface)
    # accent rule: a one-word reading takes that dictionary word's accent
    sub = pyopenjtalk.run_frontend(__import__("jaconv").kata2hira(fix.ginza_read))
    if len(sub) == 1:
        assert fix.acc == int(sub[0]["acc"])


def test_correction_reaches_the_synthesis_inputs(frontend) -> None:
    fe = frontend
    text = "人気のない道を一人で歩くのは危ない。"
    a = fe(text)
    b = fe(text, njd_hook=make_hook(normalize_text(text), tokens(text)))
    assert not np.array_equal(a.phonemes, b.phonemes)
    assert b.phonemes.size == b.word2ph.sum() and b.word2ph.size == b.bert_input_ids.size


@pytest.mark.parametrize("text", [
    "一日中雨が降っていた。",   # GiNZA splits 一 + 日中 (joined readings not used) and tags 雨 as a suffix (ウ)
    "鬼には二本の角がある。",   # counter 本 (GiNZA ポン): OpenJTalk's digit rules keep ニホン
    "厚生労働省は、新型感染症の感染者数が全国で増加傾向にあると発表した。",  # 数 inside a kanji run (GiNZA カズ)
    "彼女は日本画の大家だ。",   # 画 inside a kanji run (GiNZA エ)
    "こちらの方が安いですよ。",  # GiNZA ホウ vs OpenJTalk ホオ: the same sound, nothing to change
    "本を八冊借りた。",  # numeral + counter split by both: OpenJTalk's digit rules (ハッサツ) stay
    "準備は十分にできています。",  # GiNZA 十分 ジュウブン, the same as OpenJTalk
    "今日はいい天気ですね。",
    "「上手」と「下手」は反対の意味の言葉です。",  # with ' instead of 「」 GiNZA reads 下手 シモテ
    "何分間待った?",  # GiNZA 何 + 分間 (フンカン): not a pair, OpenJTalk's ナンプンカン stays
    "何匹いる?",  # GiNZA 何 + 匹 (ヒキ): OpenJTalk's ナンビキ stays
])
def test_no_change(frontend, text: str) -> None:
    fe = frontend
    a = fe(text)
    b = fe(text, njd_hook=make_hook(normalize_text(text), tokens(text)))
    for k in ("phonemes", "tones", "word2ph", "bert_input_ids"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))


def test_hook_on_a_chunk_and_on_other_text(frontend) -> None:
    text = "人気のない道を一人で歩くのは危ない。"
    norm = normalize_text(text)
    hook = make_hook(norm, tokens(text))
    chunk = norm[: norm.index("道") + 1]  # a chunk of the parsed text is corrected with the tokens inside it
    assert any(n["read"] == "ヒトケ" for n in hook(chunk, run_frontend(chunk)))
    other = normalize_text("別の文です。")
    assert hook(other, run_frontend(other)) == run_frontend(other)


def test_ginza_homograph_and_counter_accents(frontend) -> None:
    cases = [
        ("バスで十分ほど行くと海が見える。", "十分", "ジュップン", 1),
        ("この一行だけ読んでください。", "一行", "イチギョウ", 2),
        ("何分の一ですか。", "何分", "ナンブン", 1),
        ("三階の会議室へどうぞ。", "三階", "サンガイ", 0),
    ]
    for text, surface, expected_read, expected_acc in cases:
        norm = normalize_text(text)
        fixed, fixes = correct_njd(norm, run_frontend(norm), tokens(text))
        fix = next(f for f in fixes if f.surface == surface)
        assert fix.ginza_read == expected_read
        assert fix.acc == expected_acc
        assert any(n["string"] == surface and n["acc"] == expected_acc for n in fixed)


def test_multi_node_span_preserves_unchanged_prefix_and_word2ph(frontend) -> None:
    text = "鹿の角が落ちていた。"
    norm = normalize_text(text)
    toks = tokens(text)
    fixed, fixes = correct_njd(norm, run_frontend(norm), toks)
    assert [(n["string"], n["read"], n["acc"]) for n in fixed[:3]] == [
        ("鹿", "シカ", 0),
        ("の", "ノ", 1),
        ("角", "ツノ", 2),
    ]
    assert len(fixes) == 1 and fixes[0].surface == "角" and fixes[0].acc == 2
    g = frontend.g2p(text, njd_hook=make_hook(norm, toks))
    assert g.sep_text[:3] == ["鹿", "の", "角"]
    assert g.word2ph[1:4] == [4, 2, 4]
