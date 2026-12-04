# text_service: Japanese text frontend HTTP service

This branch (`myoland/text-service` of Myoland/Style-Bert-VITS2) is a fork of
[tsukumijima/Style-Bert-VITS2](https://github.com/tsukumijima/Style-Bert-VITS2) at rev
171f796f37651346bb5435afd75f2f6f3b335bb1. What the fork adds:

1. `style_bert_vits2/nlp/japanese/g2p.py`: `g2p()` takes an optional `njd_hook(norm_text, njd_features) -> njd_features`,
   applied right after `pyopenjtalk.run_frontend()` (default `None`: unchanged behaviour).
2. `text_service/` (this directory): an HTTP service built on the `style_bert_vits2` package (normalizer, g2p,
   mora / symbol tables, the JP-BERT tokenizer loader). Text in, the text-derived inputs of a Style-Bert-VITS2 JP-Extra
   synthesis out (phonemes, tones, languages, word2ph, JP-BERT input ids), already split into chunks that one synthesis
   call each takes. The tensors are identical to the AivisSpeech Engine's (rev 38c52df1bab6231c147b024c22b9504f5aeeed21,
   which pins this upstream rev): `pipeline.py` re-implements its accent-phrase round trip. Optional GiNZA reading
   correction (`reading.py`, a ginza-server over HTTP) through `njd_hook`. CPU only, FastAPI, no PyTorch.

Nothing else in the repository is changed. A synthesis service calls this one over HTTP (`POST /analyze`).

## Run with Docker

Build from the repository root (the image installs `style_bert_vits2` from it):

```bash
docker build -f text_service/Dockerfile -t sbv2-text-service:latest .
docker run --rm -p 127.0.0.1:8101:8101 -v <models>:/models:ro sbv2-text-service:latest
curl -s localhost:8101/health
curl -s -H 'content-type: application/json' -d '{"text":"今日はいい天気ですね。"}' localhost:8101/analyze
```

`<models>` holds `jp-bert/` (vocab.txt, tokenizer_config.json, special_tokens_map.json, tokenizer.json of
`tsukumijima/deberta-v2-large-japanese-char-wwm-onnx`; read offline) and `dictionaries/` (the AivisSpeech Engine's
`resources/dictionaries/*.dic`).

## API

`POST /analyze` JSON: `text` (required, <= `MAX_TEXT_CHARS`), `add_blank` (the voice's `data.add_blank`, default true),
`max_phonemes` (per chunk, default 900; longer text is split on sentence, then clause boundaries), `reading_correction`
(GiNZA; default from config), `prosody_correction` (pitch-accent and auxiliary-chain repair; default from config),
`accent_overrides` (optional list of `{surface, acc, occurrence?, reading?}` pitch-accent overrides), `given_tones`
(optional explicit per-mora 0/1 tones for single-chunk requests), and optional `assist_text` / `assist_text_weight`
(neutral reference sentence tokenized into `assist_bert_input_ids` for downstream BERT anchor blending, default weight
0.2). Returns `chunks` (each: `text`, `norm_text`, `phonemes`, `tones`, `languages`, `word2ph`, `bert_input_ids`),
`reading_correction` (off / applied / fallback), `reading_fixes`, `prosody_correction` (applied / off),
`assist_bert_input_ids`, `assist_text_weight`, `frontend_ms`.
Errors: 422 (bad request), 413 (text too long), 503 (loading).
`GET /health`: status, load time, GiNZA state.

## Configuration (environment)

| variable | default | |
|---|---|---|
| `TEXT_SERVICE_BERT_DIR`, `_DICT_DIR` | `/models/...` in the image | tokenizer files, OpenJTalk user dictionaries |
| `TEXT_SERVICE_MAX_TEXT_CHARS` | 1000 | |
| `TEXT_SERVICE_GINZA_URL` | (empty) | ginza-server base URL; empty = no correction |
| `TEXT_SERVICE_GINZA_DEFAULT` | 1 | correction when the request does not say (only when `GINZA_URL` is set); 0 = off unless asked |
| `TEXT_SERVICE_GINZA_TIMEOUT_S` | 2.0 | after a failure / timeout the request uses OpenJTalk readings (logged) |
| `TEXT_SERVICE_PROSODY_DEFAULT` | 1 | prosody / pitch-accent correction when the request does not say; 0 = off unless asked |
| `TEXT_SERVICE_HOST`, `TEXT_SERVICE_PORT` | 0.0.0.0, 8101 | |

## Development (Python 3.11, uv)

`pyproject.toml` here is a separate project: the service plus the fork's `style-bert-vits2` package as a path
dependency (`..`), which pulls the package's base dependencies but not its `torch` / `onnxruntime` extras or the root
project's dependency groups. The versions are pinned to the AivisSpeech Engine reference's.

```bash
cd text_service && uv sync --python 3.11
TEXT_SERVICE_BERT_DIR=<models>/jp-bert TEXT_SERVICE_DICT_DIR=<models>/dictionaries uv run pytest
# Engine reference dump (Engine venv: UV_PROJECT_ENVIRONMENT=.engine-venv uv sync --frozen in the Engine checkout)
cd <AivisSpeech-Engine> && <engine-venv>/bin/python <text_service>/tools/dump_engine_inputs.py \
  --aivmx <voice>.aivmx --sentences <text_service>/tests/data/parity_sentences.json --out <text_service>/ref/engine
uv run python tools/check_parity.py ref/engine [--write-fixture tests/data/parity_expected.npz]
uv run python tools/eval_readings.py http://<ginza-server> out.json              # GiNZA reading eval
uv run python tools/bench_frontend.py [N]
```

## License

GNU Affero General Public License v3.0 (`../LICENSE`), as Style-Bert-VITS2. `src/text_service/pipeline.py` and
`src/text_service/dictionary.py` re-implement parts of the AivisSpeech Engine (GNU LGPL v3.0, `../LGPL_LICENSE`).
Bundled pitch-accent data (`src/text_service/data/kanjium_accents.tsv.gz`) is compiled from the
[Kanjium](https://github.com/mifunetoshiro/kanjium) pitch accent dictionary by Uros O. (mifunetoshiro) and
contributors, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) (see `NOTICE`).
Data mounted at run time: the JP-BERT tokenizer files (CC BY-SA 4.0, from `ku-nlp/deberta-v2-large-japanese-char-wwm`)
and the Engine's OpenJTalk user dictionaries (each with its own license).
