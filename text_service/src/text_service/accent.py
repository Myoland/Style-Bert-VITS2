"""Japanese pitch-accent and NJD prosody repair passes.

Uses the bundled CC BY-SA 4.0 Kanjium pitch-accent table (see NOTICE) to merge
split compound nouns and align standalone noun accents with Kanjium primary
entries. All NJD transforms are pure functions that copy node dicts before
mutating them.
"""

from __future__ import annotations

from text_service.lexicon import AccentLexicon, count_moras, get_default_lexicon
from text_service.pipeline import NjdHook

__all__ = [
    "AccentLexicon",
    "apply_prosody",
    "compose_hooks",
    "count_moras",
    "get_default_lexicon",
    "make_prosody_hook",
]

_SIMPLE_CASE_PARTICLES: frozenset[str] = frozenset({"が", "を", "に", "へ", "で", "と", "は", "も", "の", "や", "か"})
_STANDALONE_NOUN_GROUPS: frozenset[str] = frozenset({"一般", "サ変接続", "形容動詞語幹", "副詞可能"})


def _is_compound_noun_part(node: dict) -> bool:
    return node["pos"] == "名詞" and node["pos_group1"] != "数" and node["chain_flag"] != 1


def _repair_compounds_and_nouns(nodes: list[dict], lexicon: AccentLexicon) -> None:
    merged_heads: set[int] = set()
    i = 0
    while i < len(nodes):
        if _is_compound_noun_part(nodes[i]):
            matched_len = 0
            for width in (3, 2):
                if i + width > len(nodes):
                    continue
                span = nodes[i : i + width]
                if not all(_is_compound_noun_part(n) for n in span):
                    continue
                joined_surface = "".join(str(n["string"]) for n in span)
                joined_read = "".join(str(n["read"]) for n in span)
                vals = lexicon.lookup_exact(joined_surface, joined_read, pos="名詞")
                if vals:
                    span_moras = sum(int(n["mora_size"]) for n in span)
                    if 0 <= vals[0] <= span_moras:
                        span[0]["acc"] = vals[0]
                        for part in span[1:]:
                            part["chain_flag"] = 1
                        merged_heads.add(i)
                        matched_len = width
                        break
            if matched_len:
                i += matched_len
                continue
        i += 1

    i = 0
    while i < len(nodes):
        j = i + 1
        while j < len(nodes) and nodes[j]["chain_flag"] == 1:
            j += 1
        if i not in merged_heads:
            head = nodes[i]
            tail = nodes[i + 1 : j]
            head_acc = int(head["acc"])
            head_moras = int(head["mora_size"])
            if (
                head["pos"] == "名詞"
                and head["pos_group1"] in _STANDALONE_NOUN_GROUPS
                and head_acc <= head_moras
                and all(t["pos"] == "助詞" and t["orig"] in _SIMPLE_CASE_PARTICLES for t in tail)
            ):
                pos_str = f"{head['pos']},{head['pos_group1']}"
                vals = lexicon.lookup_exact(str(head["string"]), str(head["read"]), pos=pos_str)
                if vals:
                    lex_acc = vals[0]
                    odaka_no = bool(tail and tail[0]["orig"] == "の" and lex_acc == head_moras and head_acc == 0)
                    if not odaka_no and head_acc != lex_acc and 0 <= lex_acc <= head_moras:
                        head["acc"] = lex_acc
        i = j


def apply_prosody(
    norm_text: str,
    njd: list[dict],
    lexicon: AccentLexicon | None = None,
) -> list[dict]:
    """Apply Kanjium compound and standalone noun accent repair to a shallow copy of NJD features."""
    del norm_text
    out = [dict(n) for n in njd]
    lex = lexicon if lexicon is not None else get_default_lexicon()
    _repair_compounds_and_nouns(out, lex)
    return out


def make_prosody_hook(lexicon: AccentLexicon | None = None) -> NjdHook:
    """Create an NjdHook that runs apply_prosody() on OpenJTalk's NJD features."""

    def hook(norm_text: str, njd: list[dict]) -> list[dict]:
        return apply_prosody(norm_text, njd, lexicon=lexicon)

    return hook


def compose_hooks(*hooks: NjdHook | None) -> NjdHook | None:
    """Compose zero or more optional NjdHooks left-to-right."""
    active = [h for h in hooks if h is not None]
    if not active:
        return None
    if len(active) == 1:
        return active[0]

    def composed(norm_text: str, njd: list[dict]) -> list[dict]:
        cur = njd
        for h in active:
            cur = h(norm_text, cur)
        return cur

    return composed
