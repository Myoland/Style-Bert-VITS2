from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from text_service.config import Settings

DATA = Path(__file__).parent / "data"


@pytest.fixture(scope="session")
def settings() -> Settings:
    s = Settings()
    for p in (s.bert_dir, s.dict_dir):
        if not p.exists():
            pytest.skip(f"model files missing: {p}")
    return s


@pytest.fixture(scope="session")
def expected() -> dict[str, dict[str, np.ndarray]]:
    """Engine tensors per label (tests/data/parity_expected.npz, written by tools/check_parity.py)."""
    z = np.load(DATA / "parity_expected.npz")
    out: dict[str, dict[str, np.ndarray]] = {}
    for key in z.files:
        if key == "__texts__":
            continue
        label, name = key.split("/")
        out.setdefault(label, {})[name] = z[key]
    texts = json.loads(str(z["__texts__"]))
    for label, d in out.items():
        d["text"] = np.array(texts[label])
    return out


@pytest.fixture(scope="session")
def frontend(settings: Settings):
    """The frontend for a JP-Extra voice (add_blank)."""
    from text_service.dictionary import apply_default_dictionaries
    from text_service.pipeline import Frontend, load_tokenizer

    apply_default_dictionaries(settings.dict_dir)
    load_tokenizer(str(settings.bert_dir))
    return Frontend(add_blank=True)
