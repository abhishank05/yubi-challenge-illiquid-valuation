FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    GEMINI_MODEL=gemini-4-hydrogen

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md SUBMISSION.md Makefile ./
COPY src/ ./src/
COPY tests/ ./tests/

RUN mkdir -p /app/artifacts

EXPOSE 8000

CMD ["python", "-m", "src.cli", "run"]
