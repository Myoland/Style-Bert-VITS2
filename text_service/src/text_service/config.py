"""Service configuration (environment variables TEXT_SERVICE_*)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_ROOT = Path(os.environ.get("TEXT_SERVICE_HOME", Path(__file__).resolve().parents[2]))


def _env(name: str, default: str) -> str:
    return os.environ.get("TEXT_SERVICE_" + name, default)


@dataclass
class Settings:
    # JP-BERT tokenizer files (vocab.txt, tokenizer_config.json, ...)
    bert_dir: Path = field(default_factory=lambda: Path(_env("BERT_DIR", str(_ROOT / "models/jp-bert"))))
    # OpenJTalk user dictionaries (*.dic), the Engine's resources/dictionaries
    dict_dir: Path = field(default_factory=lambda: Path(_env("DICT_DIR", str(_ROOT / "models/dictionaries"))))
    host: str = field(default_factory=lambda: _env("HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: int(_env("PORT", "8101")))
    max_text_chars: int = field(default_factory=lambda: int(_env("MAX_TEXT_CHARS", "1000")))
    # GiNZA reading correction
    ginza_url: str = field(default_factory=lambda: _env("GINZA_URL", ""))
    ginza_default: bool = field(default_factory=lambda: _env("GINZA_DEFAULT", "1") == "1")
    ginza_timeout_s: float = field(default_factory=lambda: float(_env("GINZA_TIMEOUT_S", "2.0")))
    prosody_default: bool = field(default_factory=lambda: _env("PROSODY_DEFAULT", "1") == "1")
