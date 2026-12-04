"""Compare our frontend's text-derived synthesis inputs with the Engine dump (tools/dump_engine_inputs.py), tensor by tensor.

usage: python tools/check_parity.py REF_DIR [--write-fixture tests/data/parity_expected.npz]
Exit 1 on any mismatch. Prints one line per mismatching sentence and a summary.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from text_service.config import Settings
from text_service.dictionary import apply_default_dictionaries
from text_service.pipeline import Frontend, load_tokenizer

KEYS = ["phonemes", "tones", "languages", "word2ph", "bert_input_ids"]
# the fixture also keeps the Engine's style vectors (checked by the synthesis service's tests)
FIXTURE_KEYS = KEYS + ["style_vec"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", type=Path)
    ap.add_argument("--write-fixture", type=Path)
    args = ap.parse_args()
    s = Settings()
    apply_default_dictionaries(s.dict_dir)
    load_tokenizer(str(s.bert_dir))
    fe = Frontend(add_blank=True)  # JP-Extra voices
    files = sorted(args.ref.glob("*.npz"))
    bad = 0
    fixture: dict[str, np.ndarray] = {}
    texts: dict[str, str] = {}
    for f in files:
        ref = np.load(f)
        label = f.stem
        got = fe(str(ref["text"]))
        diffs = []
        for k in KEYS:
            a, b = getattr(got, k), ref[k]
            if a.shape != b.shape or a.dtype != b.dtype or not np.array_equal(a, b):
                diffs.append(f"{k}: ours {a.shape} {a.dtype} vs engine {b.shape} {b.dtype}")
        if diffs:
            bad += 1
            print(f"MISMATCH {label}: {'; '.join(diffs)}  text={str(ref['text'])!r}")
        texts[label] = str(ref["text"])
        for k in FIXTURE_KEYS:
            fixture[f"{label}/{k}"] = ref[k]
        if "audio_raw" in ref.files:
            fixture[f"{label}/frames"] = np.array(ref["audio_raw"].size // 512)
    print(json.dumps({"sentences": len(files), "mismatch": bad}))
    if args.write_fixture:
        fixture["__texts__"] = np.array(json.dumps(texts, ensure_ascii=False))
        np.savez_compressed(args.write_fixture, **fixture)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
