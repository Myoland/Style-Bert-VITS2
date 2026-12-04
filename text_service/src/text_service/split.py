"""Split text that one synthesis call cannot take, on sentence boundaries.

One library call takes the whole text when JP-BERT gets at most 512 tokens (the model's position limit) and the
phoneme count stays within a GPU memory budget (the flow attention and the decoder grow with the frame count; the
P1 maximum, 833 phonemes / 2933 frames, peaked at 2.0 GB). Otherwise the text is packed greedily into chunks of
whole sentences; a single sentence that is still too long is split at commas, and as a last resort by characters.
"""

from __future__ import annotations

import re
from collections.abc import Callable

BERT_MAX_TOKENS = 512
_SENTENCE_END = re.compile(r"(?<=[。．.！!？?…\n])")
_CLAUSE_END = re.compile(r"(?<=[、，,])")


def _pieces(text: str, pattern: re.Pattern[str]) -> list[str]:
    return [p for p in pattern.split(text) if p.strip()]


def split_text(text: str, fits: Callable[[str], bool]) -> list[str]:
    """Chunks of text, each one accepted by fits(); [text] when it fits as a whole."""
    if fits(text):
        return [text]
    chunks: list[str] = []
    for sentence in _pieces(text, _SENTENCE_END):
        if fits(sentence):
            units = [sentence]
        else:
            units = []
            for clause in _pieces(sentence, _CLAUSE_END):
                if fits(clause):
                    units.append(clause)
                else:  # no boundary left: halve until it fits
                    stack = [clause]
                    while stack:
                        c = stack.pop(0)
                        if fits(c) or len(c) <= 1:
                            units.append(c)
                        else:
                            h = len(c) // 2
                            stack[:0] = [c[:h], c[h:]]
        for u in units:
            if chunks and fits(chunks[-1] + u):
                chunks[-1] += u
            else:
                chunks.append(u)
    return chunks
