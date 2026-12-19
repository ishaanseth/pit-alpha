FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_SYSTEM_PYTHON=1

RUN pip install --no-cache-dir uv==0.12.19

WORKDIR /app
COPY pyproject.toml README.md ./
COPY config ./config
COPY gold ./gold
COPY src ./src

RUN uv pip install --system --no-cache ".[gcp]"

RUN useradd --create-home --shell /bin/bash worker && \
    mkdir -p /app/data /app/site/data && \
    chown -R worker:worker /app/data /app/site
USER worker

ENTRYPOINT ["pit"]
CMD ["--help"]
