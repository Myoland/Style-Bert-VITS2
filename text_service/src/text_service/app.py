"""HTTP API: POST /analyze (Japanese text -> synthesis-call chunks with their text-derived inputs), GET /health."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator
from style_bert_vits2.nlp.japanese.normalizer import normalize_text

from text_service.accent import AccentOverride, compose_hooks, make_prosody_hook
from text_service.analyzer import Analyzer
from text_service.config import Settings
from text_service.reading import Correction, GinzaClient, make_hook

logger = logging.getLogger("text_service")


class AccentOverrideRequest(BaseModel):
    surface: Annotated[str, Field(min_length=1, description="Surface text to override")]
    acc: Annotated[int, Field(ge=0, description="Pitch-accent nucleus (0=heiban, 1..N=drop after N-th mora)")]
    occurrence: Annotated[int, Field(ge=0)] | None = Field(
        None, description="0-based occurrence index (None applies to all occurrences)")
    reading: str | None = Field(None, description="Optional katakana/hiragana reading filter")


class AnalyzeRequest(BaseModel):
    text: Annotated[str, Field(min_length=1, description="Japanese text")]
    add_blank: bool = Field(True, description="the voice model's data.add_blank (True for JP-Extra models)")
    max_phonemes: Annotated[int, Field(ge=1)] = Field(
        900, description="phonemes per chunk at most (with blanks); longer text is split on sentence boundaries")
    reading_correction: bool | None = Field(
        None, description="correct OpenJTalk readings with GiNZA (ginza-server); default from config")
    prosody_correction: bool | None = Field(
        None, description="repair pitch accents and auxiliary verb chains (Kanjium + rules); default from config")
    accent_overrides: list[AccentOverrideRequest] | None = Field(
        None, description="explicit per-surface pitch-accent overrides")
    given_tones: list[int] | None = Field(
        None, description="explicit per-mora 0/1 tones (single-chunk requests only)")
    assist_text: str | None = Field(
        None, description="optional neutral reference sentence tokenized for downstream BERT anchor blending")
    assist_text_weight: Annotated[float, Field(ge=0.0, le=1.0)] | None = Field(
        None, description="optional BERT anchor blend weight (defaults to 0.2 when assist_text is set)")

    @field_validator("given_tones")
    @classmethod
    def _validate_given_tones(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        if not v:
            raise ValueError("given_tones must not be empty")
        for idx, tone in enumerate(v):
            if isinstance(tone, bool) or tone not in (0, 1):
                raise ValueError(f"given_tones[{idx}] must be 0 or 1, got {tone!r}")
        return v


class Chunk(BaseModel):
    text: str
    norm_text: str
    phonemes: list[int]  # symbol ids, blanks interspersed
    tones: list[int]
    languages: list[int]
    word2ph: list[int]  # phonemes per JP-BERT token
    bert_input_ids: list[int]  # incl. [CLS] / [SEP]


class AnalyzeResponse(BaseModel):
    chunks: list[Chunk]
    reading_correction: str  # off / applied / fallback
    reading_fixes: int
    prosody_correction: Literal["applied", "off"] = "off"
    assist_bert_input_ids: list[int] | None = None
    assist_text_weight: float | None = None
    frontend_ms: float


class HealthResponse(BaseModel):
    status: str
    load_s: float = 0.0
    ginza: str = "not configured"


def create_app(settings: Settings | None = None, analyzer: Analyzer | None = None) -> FastAPI:
    settings = settings or Settings()
    analyzer = analyzer or Analyzer(settings)
    ginza = GinzaClient(settings.ginza_url, settings.ginza_timeout_s) if settings.ginza_url else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        await asyncio.to_thread(analyzer.start)  # dictionaries and tokenizer load once per process
        yield
        analyzer.stop()
        if ginza is not None:
            await ginza.aclose()

    app = FastAPI(title="text-service", version="0.1.0", lifespan=lifespan)
    app.state.analyzer = analyzer
    app.state.settings = settings

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse | Response:
        if not analyzer.ready:
            return Response(HealthResponse(status="loading").model_dump_json(), status_code=503,
                            media_type="application/json")
        return HealthResponse(status="ok", load_s=analyzer.load_s,
                              ginza="not configured" if ginza is None else
                              ("ok" if await ginza.healthy() else "unreachable (OpenJTalk readings only)"))

    @app.post("/analyze", response_model=AnalyzeResponse)
    async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
        if not analyzer.ready:
            raise HTTPException(503, "loading")
        text = req.text.strip()
        if not text:
            raise HTTPException(422, "text is empty")
        if len(text) > settings.max_text_chars:
            raise HTTPException(413, f"text longer than {settings.max_text_chars} characters")
        assist_text: str | None = None
        assist_weight: float | None = None
        if req.assist_text is not None:
            assist_text = req.assist_text.strip()
            if not assist_text:
                raise HTTPException(422, "assist_text is empty")
            if len(assist_text) > settings.max_text_chars:
                raise HTTPException(413, f"assist_text longer than {settings.max_text_chars} characters")
            assist_weight = 0.2 if req.assist_text_weight is None else req.assist_text_weight
        elif req.assist_text_weight is not None:
            raise HTTPException(422, "assist_text_weight requires assist_text")
        t0 = time.perf_counter()
        fixes: list[Correction] = []
        reading_hook = None
        reading = "off"
        # Default (request does not say): on whenever a ginza-server is configured.
        wanted = req.reading_correction if req.reading_correction is not None else (settings.ginza_default and ginza is not None)
        if wanted:
            if ginza is None:
                reading = "fallback"
                logger.warning("reading correction requested but no ginza-server configured: OpenJTalk readings")
            else:
                norm = normalize_text(text)
                try:
                    tokens = await ginza.tokens(norm)
                    reading_hook = make_hook(norm, tokens, fixes)
                    reading = "applied"
                except (httpx.HTTPError, ValueError) as e:
                    reading = "fallback"
                    logger.warning("ginza-server unavailable (%s: %s): OpenJTalk readings only", type(e).__name__, e)

        prosody_enabled = (
            req.prosody_correction if req.prosody_correction is not None else settings.prosody_default
        )
        overrides = tuple(
            AccentOverride(o.surface, o.acc, o.occurrence, o.reading)
            for o in (req.accent_overrides or ())
        )
        prosody_hook = (
            make_prosody_hook(overrides=overrides, enable_rules=prosody_enabled)
            if (prosody_enabled or overrides)
            else None
        )
        prosody_status: Literal["applied", "off"] = "applied" if prosody_hook is not None else "off"
        hook = compose_hooks(reading_hook, prosody_hook)

        try:
            inputs = await asyncio.wrap_future(
                analyzer.submit(text, req.add_blank, req.max_phonemes, hook, req.given_tones)
            )
            assist_ids = (
                await asyncio.wrap_future(analyzer.submit_assist(assist_text))
                if assist_text is not None
                else None
            )
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        chunks = [Chunk(text=i.text, norm_text=i.norm_text, phonemes=i.phonemes.tolist(), tones=i.tones.tolist(),
                        languages=i.languages.tolist(), word2ph=i.word2ph.tolist(),
                        bert_input_ids=i.bert_input_ids.tolist()) for i in inputs]
        return AnalyzeResponse(chunks=chunks, reading_correction=reading, reading_fixes=len(fixes),
                               prosody_correction=prosody_status, assist_bert_input_ids=assist_ids,
                               assist_text_weight=assist_weight,
                               frontend_ms=round((time.perf_counter() - t0) * 1e3, 1))

    return app


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    s = Settings()
    uvicorn.run(create_app(s), host=s.host, port=s.port, log_level="info")


if __name__ == "__main__":
    main()
