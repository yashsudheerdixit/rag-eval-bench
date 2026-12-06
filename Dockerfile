FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_EMBEDDING_BACKEND=tfidf_svd

COPY pyproject.toml README.md ./
COPY config ./config
COPY data ./data
COPY docs ./docs
COPY src ./src

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    python -m src.retrieval.indexer --rebuild

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
