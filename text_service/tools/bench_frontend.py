"""Frontend (text -> synthesis inputs) CPU time per sentence over the parity set: 1 warmup pass, then N passes.
usage: python tools/bench_frontend.py [N]"""
import json, sys, time
from pathlib import Path
import numpy as np
from text_service.config import Settings
from text_service.dictionary import apply_default_dictionaries
from text_service.pipeline import Frontend, load_tokenizer

s = Settings()
t0 = time.perf_counter(); apply_default_dictionaries(s.dict_dir); t_dict = time.perf_counter() - t0
t0 = time.perf_counter(); load_tokenizer(str(s.bert_dir)); fe = Frontend(); fe("テスト"); t_init = time.perf_counter() - t0
sent = json.loads((Path(__file__).parents[1] / "tests/data/parity_sentences.json").read_text(encoding="utf-8"))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
ms = {k: [] for k in sent}
first = {}
for r in range(n + 1):
    for k, t in sent.items():
        t0 = time.perf_counter(); fe(t); dt = (time.perf_counter() - t0) * 1e3
        if r: ms[k].append(dt)
        else: first[k] = dt
med = {k: float(np.median(v)) for k, v in ms.items()}
allv = sorted(med.values())
longest = max(sent, key=lambda k: len(sent[k]))
print(json.dumps({"dict_load_s": round(t_dict, 2), "init_s": round(t_init, 2), "runs": n, "sentences": len(sent),
  "per_sentence_median_ms": {"p50": round(float(np.percentile(allv, 50)), 1), "p95": round(float(np.percentile(allv, 95)), 1), "max": round(allv[-1], 1)},
  "first_pass_ms": {"p50": round(float(np.percentile(list(first.values()), 50)), 1), "p95": round(float(np.percentile(list(first.values()), 95)), 1), "max": round(max(first.values()), 1)},
  "longest": [longest, len(sent[longest]), round(med[longest], 1)]}, ensure_ascii=False))
