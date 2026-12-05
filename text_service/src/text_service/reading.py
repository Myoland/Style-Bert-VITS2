"""GiNZA reading correction of OpenJTalk's NJD features.

ginza-server (POST /parse?lang=ja) returns tokens with readings (Sudachi + its contextual reading head + its Stage 1
number/counter phonology) but no pitch accent. OpenJTalk gives readings and accents. The correction:

1. ginza-server parses the normalized text that OpenJTalk reads, with Japanese punctuation put back (ginza_text():
   "." -> "。" etc., and the quote ' that the normalizer writes for every bracket and quote mark back as 「 / 」 in
   turn; same length, so offsets are shared). The contextual head reads differently next to ASCII
   punctuation (今日の日本経済を...中小企業だ. -> キョウ, with 。 -> コンニチ; '下手' -> シモテ, with 「下手」 -> ヘタ). Both tokenizations are mapped to
   character spans (OpenJTalk's node strings through difflib, as it rewrites digits and some symbols: njd_spans());
   groups are the stretches between offsets that are word boundaries in both (so differently split words are
   compared whole).
2. A group is corrected when it contains a kanji, every GiNZA token in it has a reading, the GiNZA tokens are
   a. ONE token that is not context-bound (not a suffix / counter / numeral on its own, not a single kanji next to
      another kanji or a digit: see _context_bound), or
   b. a numeral + counter pair (名詞,数詞 + a 助数詞 token) that OpenJTalk reads as one dictionary word of another
      meaning (十分 ジュウブン, 一行 イッコウ, 三階 サンカイ). GiNZA's Stage 1 rules have already applied the counter's
      sound changes to the two readings (ジュッ+プン, サン+ガイ), so the joined reading is the compound's reading.
      Where OpenJTalk splits numeral and counter too (二+本, 八+冊), each piece is its own group and stays
      OpenJTalk's (its digit rules: ニホン); other GiNZA splits (一+日中 -> イチニッチュウ) are not used, as joined
      readings of split words lose the compound's sound changes, or
   c. 何 + 分, which ginza-server's Stage 1 split-idiom rule reads as a pair (ナン+プン for minutes, ナニ+ブン in
      何分にも, ナン+ブン in fractions); the boundary between them is not used even where OpenJTalk splits there too, as
      OpenJTalk's digit rules do not cover 何. Other 何 + counter splits stay OpenJTalk's (GiNZA 何+匹 ナン+ヒキ),
   and the difference survives as sound: the pronunciation derived from GiNZA's reading (step 3) differs from
   OpenJTalk's `pron` in sound() (OpenJTalk keeps base readings such as ホオ or ニジュウ+フン in `read` and applies
   the sound changes in `pron`).
3. Replacement, through pyopenjtalk's own NJD interface: unchanged leading/trailing accent phrases in multi-node
   OpenJTalk spans (such as 鹿の in 鹿の角) are preserved so kanji alignment, phrase structure, and word2ph stay intact.
   For the changed span, the GiNZA reading (as hiragana) is run through pyopenjtalk.run_frontend for `pron` and
   `mora_size`. Accent priority: (1) AccentLexicon lookup on (surface, reading, pos) (Kanjium CC BY-SA 4.0 plus
   numeral+counter phonology), (2) single-node pyopenjtalk accent, (3) safe heiban (0) fallback without copying the
   misread homograph's accent. `read` = the GiNZA reading, `string` = original kanji surface. make_label() then derives
   the accent phrases from the edited features.
No label strings are built by hand. ginza-server's `pronunciation=true` flag is not used: it only respells
particles (は -> ワ, へ -> エ) and a few set phrases, which OpenJTalk's `pron` already does.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Any

import httpx
import jaconv
import pyopenjtalk
from style_bert_vits2.nlp.japanese.mora_list import MORA_KATA_TO_MORA_PHONEMES

from text_service.lexicon import AccentLexicon, get_default_lexicon
from text_service.pipeline import NjdHook

logger = logging.getLogger(__name__)

_KANJI = re.compile(r"[㐀-䶿一-鿿豈-﫿々〆ヶ]")
_KATAKANA = re.compile(r"[ァ-ヺー]+")


@dataclass(frozen=True)
class GinzaToken:
    surface: str
    reading: str  # katakana 読み ("" when GiNZA gives none)
    pos: str  # part of speech and two subdivisions, e.g. "名詞,普通名詞,助数詞可能"


@dataclass(frozen=True)
class Correction:
    surface: str
    openjtalk_read: str
    ginza_read: str
    pron: str
    acc: int


class GinzaClient:
    def __init__(self, url: str, timeout_s: float = 2.0) -> None:
        self.url = url.rstrip("/")
        self._client = httpx.AsyncClient(timeout=timeout_s)

    async def tokens(self, text: str) -> list[GinzaToken]:
        r = await self._client.post(f"{self.url}/parse", params={"lang": "ja"},
                                    json={"paragraphs": [{"paragraphID": 1, "text": ginza_text(text)}]})
        r.raise_for_status()
        return parse_response(r.json())

    async def healthy(self) -> bool:
        try:
            return (await self._client.get(f"{self.url}/healthz")).status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        await self._client.aclose()


def parse_response(data: Any) -> list[GinzaToken]:
    """Tokens of ginza-server's /parse response: paragraphs -> sentences -> bunsetu -> tokens, each token with
    `surface` and cabocha-style `features` (pos x4, inflection x2, lemma, reading, *)."""
    out: list[GinzaToken] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if "surface" in node and "features" in node:
                f = str(node["features"]).split(",")
                reading = f[-2] if len(f) >= 2 else ""
                out.append(GinzaToken(str(node["surface"]), reading if _KATAKANA.fullmatch(reading) else "",
                                      ",".join(f[:3])))
                return
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    return out


_JA_PUNCT = {".": "。", ",": "、", "!": "！", "?": "？"}
_ASCII_PUNCT = re.compile(r"(?<!\d)[.,]|[.,](?!\d)|[!?]")  # not a decimal point / digit group separator
_QUOTE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")  # not an apostrophe inside an English word (don't)


def ginza_text(norm_text: str) -> str:
    """What ginza-server parses: the normalized text with Japanese punctuation put back, character for character
    (12.5 keeps its point), and quotes ' as 「 and 」 in turn (an apostrophe inside an English word stays)."""
    text = _ASCII_PUNCT.sub(lambda m: _JA_PUNCT[m.group()], norm_text)
    quotes = iter("「」" * len(text))
    return _QUOTE.sub(lambda m: next(quotes), text)


def _spans(pieces: list[str], text: str) -> list[tuple[int, int]] | None:
    spans = []
    pos = 0
    for p in pieces:
        if not p:
            spans.append((pos, pos))
            continue
        i = text.find(p, pos)
        if i < 0 or text[pos:i].strip():
            return None
        spans.append((i, i + len(p)))
        pos = i + len(p)
    return spans


_VOWEL_KANA = {"a": "ア", "i": "イ", "u": "ウ", "e": "エ", "o": "オ", "N": "ン"}
_SAME_SOUND = str.maketrans({"ヂ": "ジ", "ヅ": "ズ"})


def sound(kana: str) -> str:
    """A katakana reading or OpenJTalk `pron` as heard, so that both compare in one sound space: devoicing marks
    dropped, ヂ / ヅ as the same-sounding ジ / ズ (ミカヅキ = ミカズキ), each ー spelled as the vowel before it
    (ホー = ホオ), and the long vowels written エイ / オウ spelled as pronounced, エエ / オオ (セイブツ = セーブツ ->
    セエブツ, ケイイ = ケーイ -> ケエイ, サントウ = サントー -> サントオ). OpenJTalk's dictionary `pron` writes long
    vowels with ー; written readings (GiNZA's, the eval's expected ones, and OpenJTalk's `pron` of kana it has no
    word for) keep イ / ウ."""
    out: list[str] = []
    long = False  # out[-1] is the second half of a long vowel
    for ch in kana.replace("’", "").translate(_SAME_SOUND):
        v = MORA_KATA_TO_MORA_PHONEMES.get(out[-1], (None, None))[1] if out else None
        long = (ch == "ー" and v in _VOWEL_KANA) or (not long and (ch, v) in (("イ", "e"), ("ウ", "o")))
        out.append(_VOWEL_KANA[v] if long else ch)
    return "".join(out)


def sounds_contain(heard: str, word: str) -> bool:
    """Whether `heard` (a pron) contains the reading `word` in sound(). Each stretch of `heard` is mapped on its own,
    so the word before cannot change it (ヤマノウエ contains ウエ although the whole maps to ヤマノオエ)."""
    w = sound(word)
    return any(sound(heard[a:b]) == w for a in range(len(heard)) for b in range(a + 1, len(heard) + 1))


def njd_spans(njd: list[dict], text: str) -> list[tuple[int, int]]:
    """Character spans of the NJD nodes in text. OpenJTalk returns the node strings in full width ('.' -> '．',
    undone by NFKC) and rewrites some of them (digits 12.5 -> 十二．五, ' -> ’, - -> −). The strings are aligned to the
    text with difflib; in a rewritten stretch only its ends are word boundaries: its first node spans all of it, the
    others are empty at its end."""
    pieces = [unicodedata.normalize("NFKC", n["string"]) for n in njd]
    ops = difflib.SequenceMatcher(None, "".join(pieces), text, autojunk=False).get_opcodes()

    def at(b: int) -> list[int]:  # text offsets of offset b of the joined node strings, one per block that has b
        return [j1 + b - i1 if tag == "equal" else (j1 if b == i1 else j2)
                for tag, i1, i2, j1, j2 in ops if i1 <= b <= i2]

    spans = []
    pos = 0
    for piece in pieces:
        spans.append((max(at(pos)), max(min(at(pos + len(piece))), max(at(pos)))))
        pos += len(piece)
    return spans


def _replacement(
    reading: str,
    nodes: list[dict],
    surface: str = "",
    pos: str = "",
    lexicon: AccentLexicon | None = None,
) -> tuple[str, int, int]:
    sub = pyopenjtalk.run_frontend(jaconv.kata2hira(reading))
    pron = "".join(n["pron"] for n in sub)
    mora = sum(int(n["mora_size"]) for n in sub)
    lex = lexicon if lexicon is not None else get_default_lexicon()
    if surface:
        lex_acc = lex.lookup(surface, reading, pos=pos)
        if lex_acc is not None and 0 <= lex_acc <= mora:
            return pron, mora, lex_acc
    if len(sub) == 1:
        acc = int(sub[0]["acc"])
    else:
        acc = 0
    return pron, mora, acc


def _context_bound(tok: GinzaToken, text: str, start: int, end: int) -> bool:
    """Tokens whose reading GiNZA cannot give on its own: suffixes and counters (本 -> ホン/ボン/ポン after the
    numeral) and numerals, whose sound changes OpenJTalk's digit rules handle, and a single kanji inside a longer kanji
    run or next to a digit (日本+画, 感染者+数, 3+階), where OpenJTalk's compound entry or digit rules carry the
    context."""
    if tok.pos.startswith(("接尾辞", "名詞,数詞")):
        return True
    if len(tok.surface) == 1:
        left = text[start - 1] if start > 0 else ""
        right = text[end] if end < len(text) else ""
        return any(_KANJI.match(c) or c.isdigit() for c in (left, right))
    return False


_COUNTER_POS = ("接尾辞,名詞的,助数詞", "名詞,普通名詞,助数詞可能")
_JOINED_PAIRS = {("何", "分")}  # split words ginza-server reads as a pair (rule 2c of the module docstring)


def _joined_pair(toks: list[GinzaToken]) -> bool:
    return len(toks) == 2 and (toks[0].surface, toks[1].surface) in _JOINED_PAIRS


def _skip_reason(gtext: str, start: int, end: int, toks: list[GinzaToken]) -> str | None:
    """Why a group's GiNZA reading is not used (rule 2 of the module docstring), None when it is a candidate."""
    if not _KANJI.search(gtext[start:end]):
        return "no kanji"
    if not toks or "".join(t.surface for t in toks) != gtext[start:end] or not all(t.reading for t in toks):
        return "no GiNZA reading"
    if len(toks) == 1:
        return "context-bound token" if _context_bound(toks[0], gtext, start, end) else None
    if len(toks) == 2 and toks[0].pos.startswith("名詞,数詞") and toks[1].pos in _COUNTER_POS or _joined_pair(toks):
        return None
    return "split by GiNZA"


_TRIMMABLE_HEAD_POS = frozenset({"名詞", "動詞", "形容詞", "副詞", "連体詞"})


def _read_prefix_match(rem_read: str, piece_read: str) -> int | None:
    n = len(piece_read)
    if not piece_read or len(rem_read) <= n:
        return None
    if rem_read.startswith(piece_read) or sound(rem_read[:n]) == sound(piece_read):
        return n
    return None


def _read_suffix_match(rem_read: str, piece_read: str) -> int | None:
    n = len(piece_read)
    if not piece_read or len(rem_read) <= n:
        return None
    if rem_read.endswith(piece_read) or sound(rem_read[-n:]) == sound(piece_read):
        return n
    return None


def _trim_unchanged_edges(
    nodes: list[dict],
    spans: list[tuple[int, int]],
    g_read: str,
) -> tuple[list[dict], list[dict], list[dict], tuple[int, int], str]:
    left = 0
    right = len(nodes)
    rem_read = g_read

    while right - left > 1:
        head = nodes[left]
        if head["pos"] not in _TRIMMABLE_HEAD_POS or head["pos_group1"] == "数":
            break
        p_end = left + 1
        while p_end < right and nodes[p_end]["chain_flag"] == 1:
            p_end += 1
        if p_end >= right:
            break
        if spans[p_end - 1][1] <= spans[left][0] or spans[p_end - 1][1] >= spans[right - 1][1]:
            break
        piece_read = "".join(n["read"] for n in nodes[left:p_end])
        matched = _read_prefix_match(rem_read, piece_read)
        if matched is None:
            break
        rem_read = rem_read[matched:]
        left = p_end

    while right - left > 1:
        tail = nodes[right - 1]
        if tail["pos"] == "助詞" and spans[right - 1][0] > spans[left][0] and spans[right - 1][1] > spans[right - 1][0]:
            matched = _read_suffix_match(rem_read, tail["read"])
            if matched is not None:
                rem_read = rem_read[:-matched]
                right -= 1
                continue
        p_start = right - 1
        while p_start > left and nodes[p_start]["chain_flag"] == 1:
            p_start -= 1
        if p_start <= left:
            break
        head = nodes[p_start]
        if head["pos"] not in _TRIMMABLE_HEAD_POS or head["pos_group1"] == "数":
            break
        if spans[p_start][0] <= spans[left][0] or spans[right - 1][1] <= spans[p_start][0]:
            break
        piece_read = "".join(n["read"] for n in nodes[p_start:right])
        matched = _read_suffix_match(rem_read, piece_read)
        if matched is None:
            break
        rem_read = rem_read[:-matched]
        right = p_start

    return nodes[:left], nodes[left:right], nodes[right:], (spans[left][0], spans[right - 1][1]), rem_read


def correct_njd(
    norm_text: str,
    njd: list[dict],
    tokens: list[GinzaToken],
    lexicon: AccentLexicon | None = None,
) -> tuple[list[dict], list[Correction]]:
    """The NJD features with GiNZA's readings applied (module docstring), and the corrections."""
    gtext = ginza_text(norm_text)
    o_spans = njd_spans(njd, norm_text)
    g_spans = _spans([t.surface for t in tokens], gtext)
    if g_spans is None:
        logger.warning("reading correction skipped: tokens do not align with the text")
        return njd, []
    common = {e for _, e in o_spans} & {e for _, e in g_spans}
    common -= {g_spans[k][1] for k in range(len(tokens) - 1) if _joined_pair(tokens[k : k + 2])}
    out: list[dict] = []
    fixes: list[Correction] = []
    i = 0
    while i < len(njd):
        # the group: OpenJTalk nodes up to the next common boundary
        j = i
        while o_spans[j][1] not in common and j < len(njd) - 1:
            j += 1
        start, end = o_spans[i][0], o_spans[j][1]
        toks = [t for t, s in zip(tokens, g_spans) if s[0] >= start and s[1] <= end and s[1] > s[0]]
        nodes = njd[i : j + 1]
        o_read = "".join(n["read"] for n in nodes)
        g_read = "".join(t.reading for t in toks)
        reason = _skip_reason(gtext, start, end, toks)
        if reason is None and g_read != o_read:
            prefix, mid_nodes, suffix, (m_start, m_end), mid_g_read = _trim_unchanged_edges(
                nodes, o_spans[i : j + 1], g_read
            )
            mid_surface = norm_text[m_start:m_end]
            mid_o_read = "".join(n["read"] for n in mid_nodes)
            pos = toks[0].pos if len(toks) == 1 else f"{mid_nodes[0]['pos']},{mid_nodes[0]['pos_group1']}"
            rep = _replacement(mid_g_read, mid_nodes, surface=mid_surface, pos=pos, lexicon=lexicon)
            if sound(rep[0]) != sound("".join(n["pron"] for n in mid_nodes)):
                pron, mora, acc = rep
                merged = dict(mid_nodes[0])
                merged.update(string=mid_surface, read=mid_g_read, pron=pron, mora_size=mora, acc=acc, orig=mid_surface)
                out.extend(prefix)
                out.append(merged)
                out.extend(suffix)
                fixes.append(Correction(mid_surface, mid_o_read, mid_g_read, pron, acc))
            else:
                out.extend(nodes)
        else:
            out.extend(nodes)
        i = j + 1
    return out, fixes


def make_hook(norm_text: str, tokens: list[GinzaToken], log: list[Correction] | None = None) -> NjdHook:
    """An NJD hook for g2p(). GiNZA parsed norm_text (the whole normalized request); the hook corrects that text
    or any chunk of it the service synthesizes separately, using the tokens that lie inside the chunk."""
    spans = _spans([t.surface for t in tokens], ginza_text(norm_text))

    def hook(text: str, njd: list[dict]) -> list[dict]:
        k = norm_text.find(text) if spans is not None else -1
        if k < 0:
            logger.warning("reading correction skipped: text not in what GiNZA parsed")
            return njd
        inside = [t for t, (a, b) in zip(tokens, spans) if a >= k and b <= k + len(text)]
        out, fixes = correct_njd(text, njd, inside)
        if log is not None:
            log.extend(f for f in fixes if f not in log)
        return out

    return hook
