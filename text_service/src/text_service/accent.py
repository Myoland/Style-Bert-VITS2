"""Japanese pitch-accent and NJD prosody repair passes.

Uses the bundled CC BY-SA 4.0 Kanjium pitch-accent table (see NOTICE) plus
principled Japanese phonology rules for auxiliary-verb chains and compound nouns.
All NJD transforms are pure functions that copy node dicts before mutating them.
"""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass

import jaconv
import pyopenjtalk

from text_service.lexicon import AccentLexicon, count_moras, get_default_lexicon
from text_service.pipeline import NjdHook
from text_service.reading import njd_spans, sound

__all__ = [
    "AccentLexicon",
    "AccentOverride",
    "apply_prosody",
    "auxiliary_phrase_accent",
    "compose_hooks",
    "count_moras",
    "get_default_lexicon",
    "make_prosody_hook",
]

_AUX_VERBS: frozenset[str] = frozenset(
    {"いる", "いく", "しまう", "くる", "おく", "みる", "ある", "あげる", "くれる", "もらう"}
)
_SIMPLE_CASE_PARTICLES: frozenset[str] = frozenset({"が", "を", "に", "へ", "で", "と", "は", "も", "の", "や", "か"})
_STANDALONE_NOUN_GROUPS: frozenset[str] = frozenset({"一般", "サ変接続", "形容動詞語幹", "副詞可能"})


@dataclass(frozen=True)
class AccentOverride:
    """Explicit caller pitch-accent override for a surface span.

    `acc` is the standard Japanese pitch-accent nucleus (0 = heiban, 1..N = drop
    after the acc-th mora of the matched span). `occurrence` is a 0-based index
    selecting a single match (None applies to every match). `reading`, when set,
    restricts the override to occurrences whose katakana reading matches.
    """

    surface: str
    acc: int
    occurrence: int | None = None
    reading: str | None = None

    def __post_init__(self) -> None:
        if not self.surface:
            raise ValueError("AccentOverride.surface must be non-empty")
        if self.acc < 0:
            raise ValueError(f"AccentOverride.acc must be >= 0, got {self.acc}")
        if self.occurrence is not None and self.occurrence < 0:
            raise ValueError(f"AccentOverride.occurrence must be >= 0, got {self.occurrence}")


def auxiliary_phrase_accent(aux_span: list[dict]) -> int:
    """Compute the standalone Tokyo Japanese accent nucleus for a て/で-auxiliary verb phrase."""
    if not aux_span:
        return 0
    aux = aux_span[0]
    aux_orig = str(aux["orig"])
    aux_str = str(aux["string"])
    total_moras = sum(int(n["mora_size"]) for n in aux_span)

    for idx in range(1, len(aux_span)):
        node = aux_span[idx]
        if node["pos"] == "助動詞" and node["orig"] == "ます":
            stem_moras = sum(int(n["mora_size"]) for n in aux_span[:idx])
            if node["string"] == "ましょ" and idx + 1 < len(aux_span) and aux_span[idx + 1]["orig"] == "う":
                return min(stem_moras + int(node["mora_size"]), total_moras)
            if node["string"] == "ませ":
                return min(stem_moras + 2, total_moras)
            return min(stem_moras + 1, total_moras)

    aux_suffixes = [str(n["orig"]) for n in aux_span[1:] if n["pos"] == "助動詞"]

    if aux_orig == "しまう":
        if not aux_suffixes:
            return 0
        if aux_suffixes == ["た"]:
            return 2
        if aux_suffixes == ["ない"]:
            return 4
    elif aux_orig in ("くる", "みる"):
        if not aux_suffixes or aux_suffixes in (["た"], ["ない"]):
            return 1
    elif aux_orig == "ある":
        if not aux_suffixes or aux_suffixes == ["た"]:
            return 1
    elif aux_orig == "いる":
        if not aux_suffixes or aux_suffixes == ["た"]:
            return 0
        if aux_suffixes == ["ない"]:
            return 2
    elif aux_orig in ("おく", "いく", "あげる", "くれる", "もらう") and (
        not aux_suffixes or aux_suffixes in (["た"], ["ない"])
    ):
        return 0

    surface = "".join(str(n["string"]) for n in aux_span)
    if aux_str and surface:
        sub = pyopenjtalk.run_frontend(surface)
        if sub:
            acc = int(sub[0]["acc"])
            if 0 <= acc <= total_moras:
                return acc
    return 0


def _iru_needs_split(aux_span: list[dict]) -> bool:
    return any(n["pos"] == "助動詞" and n["orig"] in ("ます", "ない") for n in aux_span[1:])


def _is_verb_like_head(phrase: list[dict], te_idx: int) -> bool:
    head = phrase[0]
    if head["pos"] in ("動詞", "形容詞"):
        return True
    return (
        head["pos"] == "名詞"
        and head["pos_group1"] == "サ変接続"
        and any(n["pos"] == "動詞" and n["orig"] == "する" for n in phrase[1:te_idx])
    )


def _repair_auxiliary_chains(nodes: list[dict]) -> None:
    """Fix OpenJTalk's heiban+しまう overflow and kifuku-collapsing-auxiliary bugs."""
    i = 0
    while i < len(nodes):
        j = i + 1
        while j < len(nodes) and nodes[j]["chain_flag"] == 1:
            j += 1
        phrase = nodes[i:j]
        if len(phrase) >= 3:
            for k in range(1, len(phrase) - 1):
                te_node = phrase[k]
                aux_node = phrase[k + 1]
                if (
                    te_node["pos"] == "助詞"
                    and te_node["pos_group1"] == "接続助詞"
                    and te_node["orig"] in ("て", "で")
                    and aux_node["pos"] == "動詞"
                    and aux_node["pos_group1"] == "非自立"
                    and aux_node["orig"] in _AUX_VERBS
                    and aux_node["chain_flag"] == 1
                    and _is_verb_like_head(phrase, k)
                ):
                    head = phrase[0]
                    head_acc = int(head["acc"])
                    prefix_moras = sum(int(n["mora_size"]) for n in phrase[: k + 1])
                    total_moras = sum(int(n["mora_size"]) for n in phrase)
                    aux_span = phrase[k + 1 :]

                    if aux_node["orig"] == "しまう" and head_acc >= total_moras:
                        head["acc"] = 0
                        aux_node["chain_flag"] = 0
                        aux_node["acc"] = auxiliary_phrase_accent(aux_span)
                        break

                    if 0 < head_acc <= prefix_moras:
                        if aux_node["orig"] == "いる" and not _iru_needs_split(aux_span):
                            break
                        aux_node["chain_flag"] = 0
                        aux_node["acc"] = auxiliary_phrase_accent(aux_span)
                        break
        i = j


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


def _apply_overrides(norm_text: str, nodes: list[dict], overrides: Sequence[AccentOverride]) -> None:
    if not overrides:
        return
    spans = njd_spans(nodes, norm_text)
    for ov in overrides:
        target = unicodedata.normalize("NFKC", ov.surface)
        target_read = jaconv.hira2kata(ov.reading) if ov.reading else None
        occ_idx = 0
        search_pos = 0
        while True:
            match_start = norm_text.find(target, search_pos)
            if match_start < 0:
                break
            match_end = match_start + len(target)
            search_pos = match_end

            matched = [idx for idx, (a, b) in enumerate(spans) if a < match_end and b > match_start]
            if not matched:
                continue
            last_idx = matched[-1]
            while (
                last_idx + 1 < len(nodes)
                and spans[last_idx + 1] == (match_end, match_end)
                and spans[last_idx][1] == match_end
                and nodes[last_idx + 1]["pos"] != "記号"
            ):
                last_idx += 1
                matched.append(last_idx)

            if target_read is not None:
                span_read = "".join(str(nodes[idx]["read"]) for idx in matched)
                if span_read != target_read and sound(span_read) != sound(target_read):
                    continue

            if ov.occurrence is None or occ_idx == ov.occurrence:
                total_moras = sum(int(nodes[idx]["mora_size"]) for idx in matched)
                if not (0 <= ov.acc <= total_moras):
                    raise ValueError(
                        f"AccentOverride acc={ov.acc} out of range 0..{total_moras} for surface {ov.surface!r}"
                    )
                first = matched[0]
                if first > 0:
                    nodes[first]["chain_flag"] = 0
                for idx in matched[1:]:
                    nodes[idx]["chain_flag"] = 1
                nodes[first]["acc"] = ov.acc
            occ_idx += 1


def apply_prosody(
    norm_text: str,
    njd: list[dict],
    lexicon: AccentLexicon | None = None,
    overrides: Sequence[AccentOverride] = (),
    *,
    enable_rules: bool = True,
) -> list[dict]:
    """Apply NJD prosody passes (auxiliary chains, compounds/nouns, explicit overrides) to a shallow copy."""
    out = [dict(n) for n in njd]
    if enable_rules:
        lex = lexicon if lexicon is not None else get_default_lexicon()
        _repair_auxiliary_chains(out)
        _repair_compounds_and_nouns(out, lex)
    if overrides:
        _apply_overrides(norm_text, out, overrides)
    return out


def make_prosody_hook(
    lexicon: AccentLexicon | None = None,
    overrides: Sequence[AccentOverride] = (),
    *,
    enable_rules: bool = True,
) -> NjdHook:
    """Create an NjdHook that runs apply_prosody() on OpenJTalk's NJD features."""
    ov_tuple = tuple(overrides)

    def hook(norm_text: str, njd: list[dict]) -> list[dict]:
        return apply_prosody(norm_text, njd, lexicon=lexicon, overrides=ov_tuple, enable_rules=enable_rules)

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
