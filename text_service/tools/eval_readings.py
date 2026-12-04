"""Item 4 evaluation: reading accuracy of OpenJTalk alone vs with the GiNZA correction, and the change check.

Reading sets (tests/data/reading_candidates.json: the model-written candidate set; tests/data/reading_alice47.json:
Alice's 47 sentences): sentences with reading-ambiguous words, each with target words and the expected 読み
(katakana, "A|B" = either is right). A target is read right when the pronunciation of the NJD nodes overlapping its
span (`pron`) contains the expected reading, both compared in one sound space (reading.sounds_contain() /
reading.sound(): ー spelled as the vowel, エイ/オウ as pronounced エエ/オオ). `pron` is what is heard: OpenJTalk keeps
base readings in `read` (三匹 サンヒキ) and applies sound changes in `pron` (サンビキ). Each set splits into
  misread: OpenJTalk alone gets at least one target wrong
  ambiguous-ok: OpenJTalk alone gets all targets right (checks that GiNZA does not break them)
Per target, `ginza_raw` is GiNZA's own reading of the tokens overlapping the target: when it is right but the
corrected reading is not, the miss is the rule's, otherwise GiNZA's.
Normal set (tests/data/parity_sentences.json): the synthesis inputs (phonemes, tones, word2ph, BERT ids) with and
without the correction; every change is listed.

--rule-module FILE scores another version of the rule (e.g. `git show b0c6bac:ncnn-tts/src/oyomi_tts/reading.py` in Myoland/myoland.tts, the rule before it moved here) with the
same data and scoring.

usage: eval_readings.py GINZA_URL OUT_JSON [--rule-module FILE] [--record-tokens FILE]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import httpx
import numpy as np
from style_bert_vits2.nlp.japanese.normalizer import normalize_text
from style_bert_vits2.nlp.japanese.pyopenjtalk_worker import run_frontend

from text_service import reading
from text_service.config import Settings
from text_service.dictionary import apply_default_dictionaries
from text_service.pipeline import Frontend, load_tokenizer
from text_service.reading import njd_spans, sound, sounds_contain

DATA = Path(__file__).parents[1] / "tests" / "data"
SETS = {"candidates": "reading_candidates.json", "alice47": "reading_alice47.json"}


def overlapping(spans: list[tuple[int, int]], k: int, n: int) -> list[int]:
    return [i for i, (a, b) in enumerate(spans) if a < k + n and b > k]


def target_reads(norm: str, njd: list[dict], surface: str) -> str:
    k = norm.find(surface)
    spans = njd_spans(njd, norm)
    if k < 0:
        return "<surface not in normalized text>"
    return "".join(njd[i]["pron"] for i in overlapping(spans, k, len(surface)))


def acc(sel: list[dict]) -> dict:
    ts = [t for r in sel for t in r["targets"]]
    return {"sentences": len(sel), "targets": len(ts),
            "openjtalk_targets_ok": sum(t["openjtalk_ok"] for t in ts),
            "ginza_targets_ok": sum(t["ginza_ok"] for t in ts),
            "openjtalk_sentences_ok": sum(r["openjtalk_ok"] for r in sel),
            "ginza_sentences_ok": sum(r["ginza_ok"] for r in sel),
            "ginza_broke_targets": sum(t["openjtalk_ok"] and not t["ginza_ok"] for t in ts),
            "ginza_fixed_targets": sum(not t["openjtalk_ok"] and t["ginza_ok"] for t in ts)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ginza_url")
    ap.add_argument("out", type=Path)
    ap.add_argument("--rule-module", type=Path)
    ap.add_argument("--record-tokens", type=Path)
    args = ap.parse_args()
    rule = reading
    if args.rule_module:
        spec = importlib.util.spec_from_file_location("rule_under_test", args.rule_module)
        rule = sys.modules["rule_under_test"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rule)
    to_ginza = getattr(rule, "ginza_text", lambda t: t)  # the text the rule's client sends to ginza-server
    s = Settings()
    apply_default_dictionaries(s.dict_dir)
    client = httpx.Client(timeout=30)
    recorded: dict[str, object] = {}

    def ginza(norm: str):
        r = client.post(args.ginza_url.rstrip("/") + "/parse", params={"lang": "ja"},
                        json={"paragraphs": [{"paragraphID": 1, "text": to_ginza(norm)}]})
        r.raise_for_status()
        recorded[norm] = r.json()
        return rule.parse_response(r.json())

    out: dict[str, object] = {"rule_module": str(args.rule_module or "text_service.reading")}
    for name, file in SETS.items():
        rows = []
        for text, targets in json.loads((DATA / file).read_text(encoding="utf-8")):
            norm = normalize_text(text)
            njd = run_frontend(norm)
            tokens = ginza(norm)
            fixed, fixes = rule.correct_njd(norm, njd, tokens)
            g_spans = reading._spans([t.surface for t in tokens], to_ginza(norm))
            t_rows = []
            for surface, expected in targets:
                o, g = target_reads(norm, njd, surface), target_reads(norm, fixed, surface)
                k = norm.find(surface)
                raw = "+".join(tokens[i].reading for i in overlapping(g_spans, k, len(surface))) if g_spans else ""
                es = expected.split("|")
                t_rows.append({"surface": surface, "expected": expected, "expected_sound": [sound(e) for e in es],
                               "openjtalk": sound(o), "ginza": sound(g), "ginza_raw": raw,
                               "openjtalk_ok": any(sounds_contain(o, e) for e in es),
                               "ginza_ok": any(sounds_contain(g, e) for e in es),
                               "ginza_raw_ok": any(sounds_contain(raw.replace("+", ""), e) for e in es)})
            rows.append({"text": text, "targets": t_rows, "corrections": [f.__dict__ for f in fixes],
                         "openjtalk_ok": all(t["openjtalk_ok"] for t in t_rows),
                         "ginza_ok": all(t["ginza_ok"] for t in t_rows)})
        out[name] = {"misread": acc([r for r in rows if not r["openjtalk_ok"]]),
                     "ambiguous_ok": acc([r for r in rows if r["openjtalk_ok"]]),
                     "all": acc(rows), "rows": rows}

    # normal set: synthesis inputs with vs without correction
    load_tokenizer(str(s.bert_dir))
    fe = Frontend()
    changed = []
    normal = json.loads((DATA / "parity_sentences.json").read_text(encoding="utf-8"))
    for label, text in normal.items():
        norm = normalize_text(text.strip())
        log: list = []
        a = fe(text)
        b = fe(text, njd_hook=rule.make_hook(norm, ginza(norm), log))
        same = all(np.array_equal(getattr(a, k), getattr(b, k))
                   for k in ("phonemes", "tones", "word2ph", "bert_input_ids"))
        if not same or log:
            changed.append({"label": label, "text": text, "inputs_changed": not same,
                            "corrections": [f.__dict__ for f in log]})
    out["normal"] = {"sentences": len(normal), "changed": len([c for c in changed if c["inputs_changed"]]),
                     "details": changed}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: {m: v[m] for m in ("misread", "ambiguous_ok", "all")} for k, v in out.items() if k in SETS},
                     ensure_ascii=False))
    print(json.dumps({"normal": {k: v for k, v in out["normal"].items() if k != "details"}}, ensure_ascii=False))
    if args.record_tokens:
        args.record_tokens.write_text(json.dumps(recorded, ensure_ascii=False))


if __name__ == "__main__":
    main()
