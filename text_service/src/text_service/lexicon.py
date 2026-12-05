"""Japanese pitch-accent lexicon backed by bundled CC BY-SA 4.0 Kanjium data and numeral+counter rules."""

from __future__ import annotations

import functools
import gzip
import importlib.resources
import re
import unicodedata
from pathlib import Path

import jaconv

_TAG_RE = re.compile(r"\(([^)]+)\)")
_SMALL_KANA = frozenset("ャュョァィゥェォヮヵヶ")

_KANJI_NUM_MAP: dict[str, str] = {
    "一": "1",
    "二": "2",
    "三": "3",
    "四": "4",
    "五": "5",
    "六": "6",
    "七": "7",
    "八": "8",
    "九": "9",
    "十": "10",
    "十一": "11",
    "十二": "12",
    "十三": "13",
    "十四": "14",
    "十五": "15",
    "十六": "16",
    "十七": "17",
    "十八": "18",
    "十九": "19",
    "二十": "20",
    "三十": "30",
    "四十": "40",
    "五十": "50",
    "何": "何",
}

# Hand-written fallback table for numeral+counter expressions whose kanji or Arabic-digit
# surface forms are omitted from Kanjium (for example 10分/十分, 1行/一行, 3階/三階).
# Accent nuclei follow standard Tokyo Japanese numeral+counter phonology (NHK日本語発音アクセント新辞典
# counter appendix rules: pre-accented counters such as 分/本/個 drop on the numeral's last
# non-moraic-nasal/geminate mora; 階 is heiban except 7階; 冊/匹 drop before the counter on
# geminate numerals 1/6/8/10) and are cross-checked against matching Kanjium CC BY-SA 4.0
# entries where present (for example 1時=2, 2時=1, 10日=0, 1人=2, 2人=3, 3人=3).
# Used only when AccentLexicon.lookup_exact() finds no Kanjium entry (especially during GiNZA
# homograph reading replacement in reading.py).
_COUNTER_RULES: dict[str, dict[tuple[str, str], int]] = {
    "分": {
        ("1", "イップン"): 1,
        ("2", "ニフン"): 1,
        ("3", "サンプン"): 1,
        ("4", "ヨンプン"): 1,
        ("5", "ゴフン"): 1,
        ("6", "ロップン"): 1,
        ("7", "ナナフン"): 2,
        ("7", "シチフン"): 2,
        ("8", "ハップン"): 1,
        ("8", "ハチフン"): 2,
        ("9", "キュウフン"): 1,
        ("10", "ジュップン"): 1,
        ("10", "ジップン"): 1,
        ("何", "ナンプン"): 1,
        ("何", "ナンブン"): 1,
    },
    "時": {
        ("1", "イチジ"): 2,
        ("2", "ニジ"): 1,
        ("3", "サンジ"): 1,
        ("4", "ヨジ"): 1,
        ("5", "ゴジ"): 1,
        ("6", "ロクジ"): 2,
        ("7", "シチジ"): 2,
        ("8", "ハチジ"): 2,
        ("9", "クジ"): 1,
        ("10", "ジュウジ"): 1,
        ("11", "ジュウイチジ"): 4,
        ("12", "ジュウニジ"): 3,
        ("何", "ナンジ"): 1,
    },
    "階": {
        ("1", "イッカイ"): 0,
        ("2", "ニカイ"): 0,
        ("3", "サンガイ"): 0,
        ("3", "サンカイ"): 0,
        ("4", "ヨンカイ"): 0,
        ("5", "ゴカイ"): 0,
        ("6", "ロッカイ"): 0,
        ("7", "ナナカイ"): 2,
        ("8", "ハッカイ"): 0,
        ("9", "キュウカイ"): 0,
        ("10", "ジュッカイ"): 0,
        ("10", "ジッカイ"): 0,
        ("何", "ナンガイ"): 0,
        ("何", "ナンカイ"): 0,
    },
    "行": {
        ("1", "イチギョウ"): 2,
        ("2", "ニギョウ"): 1,
        ("3", "サンギョウ"): 1,
        ("4", "ヨンギョウ"): 1,
        ("5", "ゴギョウ"): 1,
        ("6", "ロクギョウ"): 2,
        ("7", "ナナギョウ"): 2,
        ("8", "ハチギョウ"): 2,
        ("9", "キュウギョウ"): 1,
        ("10", "ジュウギョウ"): 1,
        ("何", "ナンギョウ"): 1,
    },
    "人": {
        ("1", "ヒトリ"): 2,
        ("2", "フタリ"): 3,
        ("3", "サンニン"): 3,
        ("4", "ヨニン"): 2,
        ("5", "ゴニン"): 2,
        ("6", "ロクニン"): 2,
        ("7", "ナナニン"): 2,
        ("7", "シチニン"): 2,
        ("8", "ハチニン"): 2,
        ("9", "キュウニン"): 1,
        ("10", "ジュウニン"): 1,
        ("何", "ナンニン"): 1,
    },
    "本": {
        ("1", "イッポン"): 1,
        ("2", "ニホン"): 1,
        ("3", "サンボン"): 1,
        ("4", "ヨンホン"): 1,
        ("5", "ゴホン"): 1,
        ("6", "ロッポン"): 1,
        ("7", "ナナホン"): 2,
        ("8", "ハッポン"): 1,
        ("9", "キュウホン"): 1,
        ("10", "ジュッポン"): 1,
        ("10", "ジッポン"): 1,
        ("何", "ナンボン"): 1,
    },
    "冊": {
        ("1", "イッサツ"): 3,
        ("2", "ニサツ"): 1,
        ("3", "サンサツ"): 1,
        ("4", "ヨンサツ"): 1,
        ("5", "ゴサツ"): 1,
        ("6", "ロクサツ"): 2,
        ("7", "ナナサツ"): 2,
        ("8", "ハッサツ"): 3,
        ("9", "キュウサツ"): 1,
        ("10", "ジュッサツ"): 3,
        ("10", "ジッサツ"): 3,
        ("何", "ナンサツ"): 1,
    },
    "日": {
        ("1", "ツイタチ"): 4,
        ("2", "フツカ"): 0,
        ("3", "ミッカ"): 0,
        ("4", "ヨッカ"): 0,
        ("5", "イツカ"): 0,
        ("6", "ムイカ"): 0,
        ("7", "ナノカ"): 0,
        ("8", "ヨウカ"): 0,
        ("9", "ココノカ"): 0,
        ("10", "トオカ"): 0,
        ("14", "ジュウヨッカ"): 1,
        ("20", "ハツカ"): 0,
        ("何", "ナンニチ"): 1,
    },
    "枚": {
        ("1", "イチマイ"): 2,
        ("2", "ニマイ"): 1,
        ("3", "サンマイ"): 1,
        ("4", "ヨンマイ"): 1,
        ("5", "ゴマイ"): 1,
        ("6", "ロクマイ"): 2,
        ("7", "ナナマイ"): 2,
        ("8", "ハチマイ"): 2,
        ("9", "キュウマイ"): 1,
        ("10", "ジュウマイ"): 1,
        ("何", "ナンマイ"): 1,
    },
    "個": {
        ("1", "イッコ"): 1,
        ("2", "ニコ"): 1,
        ("3", "サンコ"): 1,
        ("4", "ヨンコ"): 1,
        ("5", "ゴコ"): 1,
        ("6", "ロッコ"): 1,
        ("7", "ナナコ"): 2,
        ("8", "ハッコ"): 1,
        ("9", "キュウコ"): 1,
        ("10", "ジュッコ"): 1,
        ("10", "ジッコ"): 1,
        ("何", "ナンコ"): 1,
    },
    "匹": {
        ("1", "イッピキ"): 3,
        ("2", "ニヒキ"): 1,
        ("3", "サンビキ"): 1,
        ("4", "ヨンヒキ"): 1,
        ("5", "ゴヒキ"): 1,
        ("6", "ロッピキ"): 3,
        ("7", "ナナヒキ"): 2,
        ("8", "ハッピキ"): 3,
        ("9", "キュウヒキ"): 1,
        ("10", "ジュッピキ"): 3,
        ("10", "ジッピキ"): 3,
        ("何", "ナンビキ"): 1,
    },
}


def count_moras(kana: str) -> int:
    """Count moras in a katakana/hiragana string (combining small kana share the preceding mora)."""
    kata = jaconv.hira2kata(kana)
    return sum(1 for ch in kata if ch not in _SMALL_KANA and ch != "’")


def _pos_to_kanjium_tag(pos: str) -> str:
    if not pos:
        return ""
    if "副詞" in pos:
        return "副"
    if "感動詞" in pos:
        return "感"
    if "代名詞" in pos:
        return "代"
    if "形容動詞" in pos or "形状詞" in pos:
        return "形動"
    if "動詞" in pos:
        return "動"
    if "名詞" in pos:
        return "名"
    return ""


def _parse_accent_spec(spec: str, pos: str = "") -> tuple[int, ...]:
    tagged: list[tuple[frozenset[str], int]] = []
    active_tags: frozenset[str] = frozenset()
    for part in spec.split(","):
        m = _TAG_RE.match(part)
        if m:
            active_tags = frozenset(m.group(1).split(";"))
            num = int(part[m.end() :])
        else:
            num = int(part)
        tagged.append((active_tags, num))

    want_tag = _pos_to_kanjium_tag(pos)
    if want_tag:
        matched = [acc for tags, acc in tagged if want_tag in tags]
        if matched:
            return tuple(dict.fromkeys(matched))
    return tuple(dict.fromkeys(acc for _, acc in tagged))


def _counter_accent(surface_nfkc: str, reading_kata: str) -> int | None:
    if len(surface_nfkc) < 2:
        return None
    counter = surface_nfkc[-1]
    rules = _COUNTER_RULES.get(counter)
    if rules is None:
        return None
    num_raw = surface_nfkc[:-1]
    num_key = _KANJI_NUM_MAP.get(num_raw, num_raw)
    hit = rules.get((num_key, reading_kata))
    if hit is not None:
        return hit
    if counter == "分" and num_key.isdigit() and 11 <= int(num_key) <= 99:
        moras = count_moras(reading_kata)
        if reading_kata.endswith(("ップン", "ンプン")) and moras >= 4:
            return moras - 3
        if reading_kata.endswith("フン") and moras >= 3:
            return moras - 2
    return None


class AccentLexicon:
    """Pitch-accent dictionary backed by compiled Kanjium data plus numeral+counter rules."""

    def __init__(self, entries: dict[tuple[str, str], str]) -> None:
        self._entries = entries

    @classmethod
    def from_tsv_gz(cls, path: Path | importlib.resources.abc.Traversable) -> AccentLexicon:
        entries: dict[tuple[str, str], str] = {}
        with path.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.rstrip("\n")
                if not stripped:
                    continue
                surface, reading, spec = stripped.split("\t")
                entries.setdefault((surface, reading or surface), spec)
        return cls(entries)

    def __len__(self) -> int:
        return len(self._entries)

    def lookup_exact(self, surface: str, reading_kata: str, pos: str = "") -> tuple[int, ...]:
        """Exact Kanjium table match (returns all accepted accents, primary first, or empty tuple)."""
        sn = unicodedata.normalize("NFKC", surface)
        rk = jaconv.hira2kata(reading_kata)
        spec = self._entries.get((sn, rk))
        if spec is None:
            return ()
        return _parse_accent_spec(spec, pos)

    def lookup_all(self, surface: str, reading_kata: str, pos: str = "") -> tuple[int, ...]:
        """Return all accepted accents (primary first), falling back to numeral+counter rules."""
        exact = self.lookup_exact(surface, reading_kata, pos)
        if exact:
            return exact
        sn = unicodedata.normalize("NFKC", surface)
        rk = jaconv.hira2kata(reading_kata)
        counter_acc = _counter_accent(sn, rk)
        return (counter_acc,) if counter_acc is not None else ()

    def lookup(self, surface: str, reading_kata: str, pos: str = "") -> int | None:
        """Return the primary pitch-accent nucleus for (surface, reading_kata), or None."""
        vals = self.lookup_all(surface, reading_kata, pos)
        return vals[0] if vals else None


@functools.lru_cache(maxsize=1)
def get_default_lexicon() -> AccentLexicon:
    """Lazy-loaded singleton for the bundled Kanjium pitch-accent lexicon."""
    data_file = importlib.resources.files("text_service.data") / "kanjium_accents.tsv.gz"
    return AccentLexicon.from_tsv_gz(data_file)
