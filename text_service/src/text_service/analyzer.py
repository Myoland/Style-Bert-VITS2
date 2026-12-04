"""Text -> the chunks one synthesis call each takes, with their text-derived inputs.

All frontend work runs in one worker thread: OpenJTalk (pyopenjtalk) is process-wide state.
"""

from __future__ import annotations

import concurrent.futures
import logging
import time
from collections.abc import Sequence

from text_service.accent import get_default_lexicon
from text_service.config import Settings
from text_service.dictionary import apply_default_dictionaries
from text_service.pipeline import Frontend, NjdHook, TextInput, load_tokenizer
from text_service.split import BERT_MAX_TOKENS, split_text

logger = logging.getLogger(__name__)


class Analyzer:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.ready = False
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="text-service")
        self._frontends: dict[bool, Frontend] = {}
        self.load_s = 0.0

    def start(self) -> None:
        t0 = time.perf_counter()

        def load() -> None:
            apply_default_dictionaries(self.settings.dict_dir)
            load_tokenizer(str(self.settings.bert_dir))
            self._frontends = {blank: Frontend(add_blank=blank) for blank in (True, False)}
            get_default_lexicon()
            self._frontends[True]("テストです。")  # warm up OpenJTalk and the tokenizer

        self._pool.submit(load).result()
        self.load_s = round(time.perf_counter() - t0, 2)
        logger.info("text frontend ready in %.2f s", self.load_s)
        self.ready = True

    def stop(self) -> None:
        self.ready = False
        self._pool.shutdown(wait=True)

    def submit(
        self,
        text: str,
        add_blank: bool,
        max_phonemes: int,
        njd_hook: NjdHook | None = None,
        given_tones: Sequence[int] | None = None,
    ) -> concurrent.futures.Future[list[TextInput]]:
        return self._pool.submit(self.chunks, text, add_blank, max_phonemes, njd_hook, given_tones)

    def submit_assist(self, assist_text: str) -> concurrent.futures.Future[list[int]]:
        def _tokenize() -> list[int]:
            ids = self._frontends[True].tokenize_assist(assist_text)
            if ids.size > BERT_MAX_TOKENS:
                raise ValueError(f"assist_text exceeds {BERT_MAX_TOKENS} JP-BERT tokens (got {ids.size})")
            return ids.tolist()

        return self._pool.submit(_tokenize)

    def chunks(
        self,
        text: str,
        add_blank: bool,
        max_phonemes: int,
        njd_hook: NjdHook | None = None,
        given_tones: Sequence[int] | None = None,
    ) -> list[TextInput]:
        """The text split so that each chunk fits one synthesis call (JP-BERT <= 512 tokens, phonemes <=
        max_phonemes), and each chunk's inputs. Call from the worker thread (submit())."""
        fe = self._frontends[add_blank]
        stripped = text.strip()
        if given_tones is not None:
            inp = fe(stripped, njd_hook, given_tones=given_tones)
            if inp.bert_input_ids.size > BERT_MAX_TOKENS or inp.phonemes.size > max_phonemes:
                raise ValueError(
                    f"given_tones is only supported for single-chunk texts "
                    f"(got {inp.phonemes.size} phonemes vs max_phonemes={max_phonemes})"
                )
            return [inp]

        cache: dict[str, TextInput] = {}

        def fits(t: str) -> bool:
            inp = cache[t] = fe(t, njd_hook)
            return inp.bert_input_ids.size <= BERT_MAX_TOKENS and inp.phonemes.size <= max_phonemes

        pieces = split_text(stripped, fits)
        return [cache[c] if c in cache else fe(c, njd_hook) for c in pieces]
