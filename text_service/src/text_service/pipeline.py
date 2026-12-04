# Re-implements the AivisSpeech Engine's accent-phrase round trip (AivisSpeech-Engine rev
# 38c52df1bab6231c147b024c22b9504f5aeeed21, voicevox_engine/tts_pipeline/style_bert_vits2_tts_engine.py).
# Copyright (c) the AivisSpeech Engine authors. Licensed under the GNU Lesser General Public License v3.0,
# see LGPL_LICENSE at the repository root.
"""Text -> synthesis inputs, the same tensors the AivisSpeech Engine feeds its ONNX sessions.

The Engine (reference: AivisSpeech-Engine 38c52df, style-bert-vits2 171f796) does, for /audio_query + /synthesis:
  1. create_accent_phrases(text): g2p(normalize_text(text.strip())) -> moras with 0/1 tones -> accent phrases
  2. synthesize_wave(): the accent phrases back to (kana, tone) per mora, with each phrase's tones re-derived from
     its accent nucleus -> given_phone / given_tone
  3. TTSModel.infer -> get_text_onnx(text, given_phone, given_tone): g2p again on the same text for word2ph and the
     BERT text, word2ph adjusted when the phoneme count differs, unsupported phonemes folded, symbol ids, blanks
  4. JP-BERT input ids from the joined word list (the style vector and the scales are left to the caller)
This module reproduces that chain for one text (no AudioQuery editing) on the style_bert_vits2 functions the Engine
calls. The step 2 round trip is kept: it changes tones (for example a phrase without a falling pitch ends up high to
its end), and parity needs the same tensors.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, NamedTuple

import numpy as np
from numpy.typing import NDArray
from pyopenjtalk import NJDFeature
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp import bert_models, cleaned_text_to_sequence, convert_unsupported_phones_for_current_model
from style_bert_vits2.nlp.japanese.g2p import adjust_word2ph, g2p
from style_bert_vits2.nlp.japanese.g2p_utils import kata_tone2phone_tone, phone_tone2kata_tone
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.nanairo_emoji import (
    contains_nanairo_emoji_symbols,
    normalize_nanairo_emoji_text,
    strip_nanairo_emoji_symbols,
)
from style_bert_vits2.nlp.symbols import PUNCTUATIONS

# edits the NJD features of the normalized text before g2p uses them (g2p(njd_hook=...), the GiNZA reading correction)
NjdHook = Callable[[str, list[NJDFeature]], list[NJDFeature]]


class G2PResult(NamedTuple):
    """style_bert_vits2.nlp.japanese.g2p.g2p()'s result."""

    phones: list[str]
    tones: list[int]
    word2ph: list[int]
    sep_text: list[str]
    sep_kata: list[str]
    sep_kata_with_joshi: list[str]


@dataclass
class TextInput:
    """The text part of the synthesis inputs (ncnn_tts::Input without style vector and scales), plus the text it
    came from."""

    text: str
    norm_text: str
    phonemes: NDArray[np.int64]  # [T_ph] symbol ids, blanks interspersed
    tones: NDArray[np.int64]  # [T_ph]
    languages: NDArray[np.int64]  # [T_ph]
    word2ph: NDArray[np.int64]  # [T_tok] phonemes per JP-BERT token, sum = T_ph
    bert_input_ids: NDArray[np.int64]  # [T_tok] incl. [CLS] / [SEP]
    sep_text: list[str] = field(default_factory=list)
    sep_kata: list[str] = field(default_factory=list)


# --- step 1: accent phrases (StyleBertVITS2TTSEngine.create_accent_phrases) -------------------------------------

_MORA_PATTERN: Final = re.compile(
    "|".join(map(re.escape, sorted(MORA_KATA_TO_MORA_PHONEMES.keys(), key=len, reverse=True)))
)
_LONG_PATTERN: Final = re.compile(r"(\w)(ー*)")


def _moras_per_joshi_word(sep_kata_with_joshi: list[str]) -> list[int]:
    """Mora count of each sep_kata_with_joshi element, counted the way the Engine's
    _sep_kata_with_joshi2sep_phonemes_with_joshi() splits them (punctuation chars count one each)."""

    def mora2phonemes(mora: str) -> str:
        consonant, vowel = MORA_KATA_TO_MORA_PHONEMES[mora]
        return f" {vowel}" if consonant is None else f" {consonant}${vowel}"

    def kana_moras(kana: str) -> int:
        spaced = _MORA_PATTERN.sub(lambda m: mora2phonemes(m.group()), kana)
        spaced = _LONG_PATTERN.sub(lambda m: m.group(1) + (" " + m.group(1)) * len(m.group(2)), spaced)
        return len(spaced.strip().split(" "))

    counts: list[int] = []
    for element in sep_kata_with_joshi:
        n = 0
        kana = ""
        for char in element:
            if char in PUNCTUATIONS:
                if kana:
                    n += kana_moras(kana)
                    kana = ""
                n += 1
            else:
                kana += char
        if kana:
            n += kana_moras(kana)
        counts.append(n)
    return counts


def accent_phrases(g: G2PResult) -> list[tuple[list[tuple[str, int]], int]]:
    """Accent phrases as the Engine builds them: [(moras [(kana, tone)], accent nucleus 1-based)]."""
    mora_tone_list = phone_tone2kata_tone(list(zip(g.phones, g.tones, strict=False)))
    moras_per_word = _moras_per_joshi_word(g.sep_kata_with_joshi)
    assert len(mora_tone_list) == sum(moras_per_word)

    # split where a normal mora follows punctuation
    groups: list[list[tuple[str, int]]] = []
    current: list[tuple[str, int]] = []
    for index, (mora, tone) in enumerate(mora_tone_list):
        if (index == 0 or (mora not in PUNCTUATIONS and mora_tone_list[index - 1][0] in PUNCTUATIONS)) and current:
            groups.append(current)
            current = []
        current.append((mora, tone))
    if current:
        groups.append(current)

    # split again where the pitch rises after a low (prev 1/0, cur 0, next 1), only at the start of a joshi-word
    word_index = 0
    word_mora_index = 0
    phrases: list[list[tuple[str, int]]] = []
    for group in groups:
        current = []
        force_split = False
        for index, (mora, tone) in enumerate(group):
            boundary_allowed = word_mora_index == 0
            word_mora_index += 1
            if word_mora_index >= moras_per_word[word_index]:
                word_index += 1
                word_mora_index = 0
            prev_tone = group[index - 1][1] if index > 0 else None
            next_tone = group[index + 1][1] if index < len(group) - 1 else None
            if force_split:
                phrases.append(current)
                current = [(mora, tone)]
                force_split = False
            elif (prev_tone == 1 and tone == 0 and next_tone == 1) or (prev_tone == 0 and tone == 0 and next_tone == 1):
                if boundary_allowed:
                    phrases.append(current)
                    current = [(mora, tone)]
                else:
                    force_split = True
                    current.append((mora, tone))
            else:
                current.append((mora, tone))
        if current:
            phrases.append(current)

    result: list[tuple[list[tuple[str, int]], int]] = []
    for phrase in phrases:
        accent = None
        for index, (_, tone) in enumerate(phrase):
            if tone == 1 and index < len(phrase) - 1 and phrase[index + 1][1] == 0:
                accent = index + 1
                break
        result.append((phrase, len(phrase) if accent is None else accent))
    return result


# --- step 2: accent phrases -> given phone / tone (StyleBertVITS2TTSEngine.synthesize_wave) -------------------


def given_phone_tone(phrases: list[tuple[list[tuple[str, int]], int]]) -> tuple[list[str], list[int]]:
    kata_tone: list[tuple[str, int]] = []
    for moras, accent in phrases:
        accent_index = accent - 1
        for index, (kana, _) in enumerate(moras):
            if index == 0 and accent_index != 0:
                tone = 0
            elif index <= accent_index:
                tone = 1
            else:
                tone = 0
            kata_tone.append((kana, tone))
    phone_tone = kata_tone2phone_tone(kata_tone)
    return [p for p, _ in phone_tone], [t for _, t in phone_tone]


def given_tones_to_phone_tone(g: G2PResult, given_tones: Sequence[int]) -> tuple[list[str], list[int]]:
    """Map caller-supplied per-mora 0/1 tones onto (given_phone, given_tone), bypassing accent_phrases().

    Accepts either:
      - one 0/1 tone per non-punctuation mora (punctuation slots get 0), or
      - one 0/1 tone per entry of phone_tone2kata_tone() (including punctuation with 0).
    Raises ValueError on out-of-range values or length mismatch.
    """
    if not given_tones:
        raise ValueError("given_tones must not be empty")
    for idx, t in enumerate(given_tones):
        if isinstance(t, bool) or not isinstance(t, int) or t not in (0, 1):
            raise ValueError(f"given_tones[{idx}] must be 0 or 1, got {t!r}")

    mora_tone_list = phone_tone2kata_tone(list(zip(g.phones, g.tones, strict=False)))
    total_count = len(mora_tone_list)
    non_punct_count = sum(1 for kana, _ in mora_tone_list if kana not in PUNCTUATIONS)

    if len(given_tones) == non_punct_count:
        it = iter(given_tones)
        kata_tone = [(kana, 0 if kana in PUNCTUATIONS else int(next(it))) for kana, _ in mora_tone_list]
    elif len(given_tones) == total_count:
        kata_tone = []
        for (kana, _), t in zip(mora_tone_list, given_tones, strict=True):
            if kana in PUNCTUATIONS and t != 0:
                raise ValueError(f"given_tones punctuation slot {kana!r} must be 0, got {t}")
            kata_tone.append((kana, int(t)))
    else:
        raise ValueError(
            f"given_tones length mismatch: expected {non_punct_count} (non-punctuation moras) "
            f"or {total_count} (including punctuation), got {len(given_tones)}"
        )

    phone_tone = kata_tone2phone_tone(kata_tone)
    return [p for p, _ in phone_tone], [t for _, t in phone_tone]


def _intersperse(lst: list[int], item: int) -> list[int]:
    # style_bert_vits2.models.commons.intersperse, which imports torch
    result = [item] * (len(lst) * 2 + 1)
    result[1::2] = lst
    return result


def load_tokenizer(bert_dir: str) -> None:
    """Load the JP-BERT tokenizer (BertJapaneseTokenizer) from a local dir as style_bert_vits2's JP tokenizer: g2p()
    distributes the phonemes over its tokens, and Frontend takes the BERT ids from it."""
    bert_models.load_tokenizer(Languages.JP, bert_dir)


class Frontend:
    """Japanese text -> TextInput. add_blank from the model's hyper-parameters (True for the JP-Extra models).
    load_tokenizer() first."""

    def __init__(self, add_blank: bool = True) -> None:
        self.tokenizer = bert_models.load_tokenizer(Languages.JP)
        self.add_blank = add_blank

    def g2p(self, text: str, njd_hook: NjdHook | None = None) -> G2PResult:
        # the Engine's call: use_jp_extra=True, use_nanairo=False, raise_yomi_error=False (the defaults)
        return G2PResult(*g2p(normalize_text(text), njd_hook=njd_hook))

    def tokenize_assist(self, assist_text: str) -> NDArray[np.int64]:
        """Normalize and tokenize an optional neutral reference sentence for downstream BERT anchor blending."""
        g = self.g2p(assist_text.strip())
        bert_text = "".join(g.sep_text)
        return self.tokenizer(bert_text, return_tensors="np")["input_ids"][0].astype(np.int64)

    def __call__(
        self,
        text: str,
        njd_hook: NjdHook | None = None,
        given_tones: Sequence[int] | None = None,
    ) -> TextInput:
        text = text.strip()
        g1 = self.g2p(text, njd_hook)
        if given_tones is not None:
            given_phone, given_tone = given_tones_to_phone_tone(g1, given_tones)
        else:
            given_phone, given_tone = given_phone_tone(accent_phrases(g1))

        # 3: get_text_onnx / clean_text_with_given_phone_tone (Nanairo emoji are stripped for non-Nanairo models)
        text2 = normalize_nanairo_emoji_text(text)
        if contains_nanairo_emoji_symbols(text2):
            text2 = strip_nanairo_emoji_symbols(text2)
        g2 = g1 if text2 == text else self.g2p(text2, njd_hook)
        norm_text = normalize_text(text2)
        word2ph = list(g2.word2ph)
        if len(given_phone) != sum(word2ph):
            word2ph = adjust_word2ph(word2ph, list(g2.phones), given_phone)
            if len(given_phone) != sum(word2ph):
                raise ValueError(f"Length of given_phone ({len(given_phone)}) != sum of word2ph ({sum(word2ph)})")
        phone = list(given_phone)
        tone = list(given_tone)
        convert_unsupported_phones_for_current_model(phone, tone, word2ph, Languages.JP)

        phone_ids, tone_ids, lang_ids = cleaned_text_to_sequence(phone, tone, Languages.JP)
        if self.add_blank:
            phone_ids = _intersperse(phone_ids, 0)
            tone_ids = _intersperse(tone_ids, 0)
            lang_ids = _intersperse(lang_ids, 0)
            word2ph = [w * 2 for w in word2ph]
            word2ph[0] += 1

        # 4: JP-BERT ids of the joined word list (extract_bert_feature_onnx)
        bert_text = "".join(g2.sep_text)
        assert len(word2ph) == len(bert_text) + 2, bert_text
        ids = self.tokenizer(bert_text, return_tensors="np")["input_ids"][0].astype(np.int64)

        return TextInput(
            text=text,
            norm_text=norm_text,
            phonemes=np.asarray(phone_ids, dtype=np.int64),
            tones=np.asarray(tone_ids, dtype=np.int64),
            languages=np.asarray(lang_ids, dtype=np.int64),
            word2ph=np.asarray(word2ph, dtype=np.int64),
            bert_input_ids=ids,
            sep_text=list(g2.sep_text),
            sep_kata=list(g2.sep_kata),
        )
