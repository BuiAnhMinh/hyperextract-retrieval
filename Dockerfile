FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY pyproject.toml README.md ./
COPY app ./app
RUN pip install --no-cache-dir '.[local-embeddings]'

CMD ["uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
