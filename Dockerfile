FROM python:3.11-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_XET=1 \
    ANYDECISION_ENV=production

COPY pyproject.toml README.md ./
COPY anydecision ./anydecision
COPY tune_em ./tune_em

RUN pip install --upgrade pip && \
    pip install ".[server,hf]"

EXPOSE 8000

CMD ["sh", "-c", "python -m anydecision serve --host 0.0.0.0 --port ${PORT:-8000} --model ${ANYDECISION_MODEL:?ANYDECISION_MODEL must be set}"]
