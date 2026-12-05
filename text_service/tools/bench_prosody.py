"""Benchmark Phase 2 prosody & pitch-accent accuracy BEFORE vs AFTER over the prosody benchmark suite.

Compares three configurations on the exact same cases from tests/data/prosody_benchmark.json:
  - raw_openjtalk:  Frontend with njd_hook=None (raw OpenJTalk baseline)
  - phase1_reading: Legacy Phase 1 GiNZA reading hook (old _replacement without Kanjium/counters
                    and without prefix trimming, no accent.py prosody pass)
  - phase2_prosody: Phase 2 reading.py (Kanjium + counter rules + prefix/suffix trimming)
                    composed with accent.py (Kanjium compound and standalone noun accents)

Usage:
    uv run python tools/bench_prosody.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import jaconv
import pyopenjtalk
from style_bert_vits2.constants import Languages
from style_bert_vits2.nlp.japanese.g2p_utils import phone_tone2kata_tone
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.symbols import LANGUAGE_TONE_START_MAP, SYMBOLS

from text_service.accent import compose_hooks, make_prosody_hook
from text_service.config import Settings
from text_service.dictionary import apply_default_dictionaries
from text_service.pipeline import Frontend, NjdHook, load_tokenizer
from text_service.reading import (
    GinzaToken,
    _joined_pair,
    _skip_reason,
    _spans,
    ginza_text,
    make_hook,
    njd_spans,
    parse_response,
    sound,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "tests" / "data"
_JP_TONE_OFFSET = LANGUAGE_TONE_START_MAP[Languages.JP]


def _legacy_phase1_replacement(reading: str, nodes: list[dict]) -> tuple[str, int, int]:
    sub = pyopenjtalk.run_frontend(jaconv.kata2hira(reading))
    pron = "".join(n["pron"] for n in sub)
    mora = sum(int(n["mora_size"]) for n in sub)
    if len(sub) == 1:
        acc = int(sub[0]["acc"])
    else:
        orig_mora = sum(int(n["mora_size"]) for n in nodes)
        orig_acc = int(nodes[0]["acc"])
        acc = orig_acc if orig_mora == mora and 0 <= orig_acc <= mora else 0
    return pron, mora, acc


def _make_legacy_phase1_hook(norm_text: str, tokens: list[GinzaToken]) -> NjdHook:
    spans = _spans([t.surface for t in tokens], ginza_text(norm_text))

    def hook(text: str, njd: list[dict]) -> list[dict]:
        k = norm_text.find(text) if spans is not None else -1
        if k < 0:
            return njd
        inside = [t for t, (a, b) in zip(tokens, spans) if a >= k and b <= k + len(text)]
        gtext = ginza_text(text)
        o_spans = njd_spans(njd, text)
        g_spans = _spans([t.surface for t in inside], gtext)
        if g_spans is None:
            return njd
        common = {e for _, e in o_spans} & {e for _, e in g_spans}
        common -= {g_spans[idx][1] for idx in range(len(inside) - 1) if _joined_pair(inside[idx : idx + 2])}
        out: list[dict] = []
        i = 0
        while i < len(njd):
            j = i
            while o_spans[j][1] not in common and j < len(njd) - 1:
                j += 1
            start, end = o_spans[i][0], o_spans[j][1]
            toks = [t for t, s in zip(inside, g_spans) if s[0] >= start and s[1] <= end and s[1] > s[0]]
            nodes = njd[i : j + 1]
            surface = text[start:end]
            o_read = "".join(n["read"] for n in nodes)
            g_read = "".join(t.reading for t in toks)
            reason = _skip_reason(gtext, start, end, toks)
            if (
                reason is None
                and g_read != o_read
                and sound((rep := _legacy_phase1_replacement(g_read, nodes))[0])
                != sound("".join(n["pron"] for n in nodes))
            ):
                pron, mora, acc = rep
                merged = dict(nodes[0])
                merged.update(string=surface, read=g_read, pron=pron, mora_size=mora, acc=acc, orig=surface)
                out.append(merged)
            else:
                out.extend(nodes)
            i = j + 1
        return out

    return hook


def _mora_tone_str(inp) -> str:
    phones = [SYMBOLS[i] for i in inp.phonemes[1::2]]
    tones = [int(t) - _JP_TONE_OFFSET for t in inp.tones[1::2]]
    return " ".join(f"{k}:{t}" for k, t in phone_tone2kata_tone(list(zip(phones, tones, strict=True))))


def _case_tokens(case: dict[str, Any], responses: dict[str, Any]) -> list[GinzaToken] | None:
    src = case.get("ginza_source")
    if src is None:
        return None
    if src == "recorded":
        return parse_response(responses[normalize_text(case["text"])])
    if src == "synthetic":
        return [GinzaToken(s, r, p) for s, r, p in case["ginza_tokens"]]
    raise ValueError(f"Unknown ginza_source: {src!r}")


def run_benchmark() -> dict[str, Any]:
    settings = Settings()
    apply_default_dictionaries(settings.dict_dir)
    load_tokenizer(str(settings.bert_dir))
    fe = Frontend(add_blank=True)

    cases: list[dict[str, Any]] = json.loads((DATA_DIR / "prosody_benchmark.json").read_text(encoding="utf-8"))
    responses: dict[str, Any] = json.loads((DATA_DIR / "ginza_responses.json").read_text(encoding="utf-8"))
    prosody_hook = make_prosody_hook()

    by_cat: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "raw_pass": 0, "phase1_pass": 0, "phase2_pass": 0, "regressions": 0}
    )
    details: list[dict[str, Any]] = []

    for case in cases:
        cat = case["category"]
        text = case["text"]
        norm = normalize_text(text)
        toks = _case_tokens(case, responses)

        raw_out = _mora_tone_str(fe(text, njd_hook=None))
        p1_hook = _make_legacy_phase1_hook(norm, toks) if toks is not None else None
        p1_out = _mora_tone_str(fe(text, njd_hook=p1_hook))
        p2_hook = compose_hooks(make_hook(norm, toks) if toks is not None else None, prosody_hook)
        p2_out = _mora_tone_str(fe(text, njd_hook=p2_hook))

        checks = case["checks"]
        raw_ok = all(ch["expected"] in raw_out for ch in checks)
        p1_ok = all(ch["expected"] in p1_out for ch in checks)
        p2_ok = all(ch["expected"] in p2_out for ch in checks)
        reg = (raw_ok or p1_ok) and not p2_ok

        s = by_cat[cat]
        s["total"] += 1
        s["raw_pass"] += int(raw_ok)
        s["phase1_pass"] += int(p1_ok)
        s["phase2_pass"] += int(p2_ok)
        s["regressions"] += int(reg)

        details.append(
            {
                "id": case["id"],
                "category": cat,
                "raw_ok": raw_ok,
                "phase1_ok": p1_ok,
                "phase2_ok": p2_ok,
                "regression": reg,
                "phase2_out": p2_out,
            }
        )

    totals = {
        k: sum(v[k] for v in by_cat.values()) for k in ("total", "raw_pass", "phase1_pass", "phase2_pass", "regressions")
    }
    return {"categories": dict(by_cat), "totals": totals, "details": details}


def main() -> None:
    parser = argparse.ArgumentParser(description="Before vs After prosody & pitch-accent benchmark")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON results")
    args = parser.parse_args()

    res = run_benchmark()
    cats = res["categories"]
    tot = res["totals"]

    header = f"{'Category':<28} {'Total':>5} {'Raw OJT':>12} {'Phase1+GiNZA':>14} {'Phase2':>12} {'Lift':>8} {'Regr':>5}"
    print(header)
    print("-" * len(header))
    for name, s in cats.items():
        n = s["total"]
        r_pct = 100.0 * s["raw_pass"] / n
        p1_pct = 100.0 * s["phase1_pass"] / n
        p2_pct = 100.0 * s["phase2_pass"] / n
        lift = p2_pct - p1_pct
        print(
            f"{name:<28} {n:>5} {s['raw_pass']:>3}/{n:<2} ({r_pct:4.0f}%) "
            f"{s['phase1_pass']:>4}/{n:<2} ({p1_pct:4.0f}%) "
            f"{s['phase2_pass']:>3}/{n:<2} ({p2_pct:4.0f}%) {lift:+7.1f}% {s['regressions']:>5}"
        )
    print("-" * len(header))
    n = tot["total"]
    r_pct = 100.0 * tot["raw_pass"] / n
    p1_pct = 100.0 * tot["phase1_pass"] / n
    p2_pct = 100.0 * tot["phase2_pass"] / n
    print(
        f"{'TOTAL':<28} {n:>5} {tot['raw_pass']:>3}/{n:<2} ({r_pct:4.0f}%) "
        f"{tot['phase1_pass']:>4}/{n:<2} ({p1_pct:4.0f}%) "
        f"{tot['phase2_pass']:>3}/{n:<2} ({p2_pct:4.0f}%) {p2_pct - p1_pct:+7.1f}% {tot['regressions']:>5}"
    )

    summary_json = {
        "totals": tot,
        "categories": cats,
    }
    print("\nJSON:", json.dumps(summary_json, ensure_ascii=False))

    if args.json is not None:
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
