"""Compile Kanjium's CC BY-SA 4.0 accents.txt into the compact gzipped TSV shipped with text_service.

Usage:
    uv run python tools/build_accent_table.py \
        --src /path/to/kanjium_accents.txt \
        --out src/text_service/data/kanjium_accents.tsv.gz
"""

from __future__ import annotations

import argparse
import gzip
import re
import unicodedata
from pathlib import Path

import jaconv

_ACCENT_SPEC = re.compile(r"^(?:\([^)]+\))?\d+(?:,(?:\([^)]+\))?\d+)*$")
_DEFAULT_OUT = Path(__file__).resolve().parents[1] / "src" / "text_service" / "data" / "kanjium_accents.tsv.gz"


def compile_accent_table(src: Path, out: Path) -> tuple[int, int]:
    """Compile Kanjium accents.txt into a deterministic gzipped TSV.

    Output columns (tab-separated, UTF-8, LF):
      0: surface (NFKC-normalized, e.g. fullwidth digits -> ASCII)
      1: katakana reading (empty when identical to surface)
      2: accent specification (preserving POS tags such as ``(副)0,(名)3``)

    Returns (rows_read, rows_written).
    """
    rows_read = 0
    lines: list[str] = []
    with src.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, 1):
            stripped = raw.rstrip("\r\n")
            if not stripped:
                continue
            rows_read += 1
            parts = stripped.split("\t")
            if len(parts) != 3:
                raise ValueError(f"{src}:{line_no}: expected 3 tab-separated columns, got {len(parts)}")
            surface_raw, reading_raw, accent_spec = parts
            if not _ACCENT_SPEC.fullmatch(accent_spec):
                raise ValueError(f"{src}:{line_no}: unexpected accent spec {accent_spec!r}")
            surface = unicodedata.normalize("NFKC", surface_raw)
            reading_kata = jaconv.hira2kata(reading_raw or surface_raw)
            reading_col = "" if reading_kata == surface else reading_kata
            lines.append(f"{surface}\t{reading_col}\t{accent_spec}\n")

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(lines).encode("utf-8")
    with out.open("wb") as raw_out, gzip.GzipFile(
        filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0
    ) as gz:
        gz.write(payload)
    return rows_read, len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile Kanjium accents.txt into kanjium_accents.tsv.gz")
    parser.add_argument("--src", type=Path, required=True, help="Path to Kanjium accents.txt")
    parser.add_argument("--out", type=Path, default=_DEFAULT_OUT, help="Output .tsv.gz path")
    args = parser.parse_args()
    rows_read, rows_written = compile_accent_table(args.src, args.out)
    size_kb = args.out.stat().st_size / 1024
    print(f"compiled {rows_written}/{rows_read} entries -> {args.out} ({size_kb:.1f} KiB)")


if __name__ == "__main__":
    main()
