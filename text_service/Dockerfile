# text_service: Japanese text frontend HTTP service (CPU only) on this fork's style_bert_vits2 package (no PyTorch).
# Build from the repository root:  docker build -f text_service/Dockerfile -t sbv2-text-service:latest .
# The JP-BERT tokenizer files and the OpenJTalk user dictionaries are mounted at run time (/models, see README.md).

FROM python:3.11-slim-trixie AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /src
# the style-bert-vits2 package (path dependency of text_service/pyproject.toml)
COPY pyproject.toml README.md LICENSE LGPL_LICENSE ./
COPY style_bert_vits2 style_bert_vits2
COPY text_service/pyproject.toml text_service/uv.lock text_service/README.md text_service/
COPY text_service/src text_service/src
WORKDIR /src/text_service
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_PYTHON_DOWNLOADS=never UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
RUN uv sync --frozen --no-dev --no-editable --python /usr/local/bin/python3.11

FROM python:3.11-slim-trixie
RUN useradd --system --uid 10001 --home /nonexistent --shell /usr/sbin/nologin text
COPY --from=build /opt/venv /opt/venv
COPY LICENSE LGPL_LICENSE text_service/NOTICE text_service/README.md /usr/share/doc/sbv2-text-service/
ENV PATH=/opt/venv/bin:$PATH \
    TEXT_SERVICE_BERT_DIR=/models/jp-bert \
    TEXT_SERVICE_DICT_DIR=/models/dictionaries \
    TEXT_SERVICE_PORT=8101 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_NO_ADVISORY_WARNINGS=1
USER text
EXPOSE 8101
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8101/health', timeout=3)"]
CMD ["text-service"]
