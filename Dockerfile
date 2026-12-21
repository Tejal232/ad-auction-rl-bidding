FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN useradd --create-home appuser

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e . && rm -rf src

ENV PACING_API_HOST=0.0.0.0 \
    PACING_API_PORT=8000

USER appuser
EXPOSE 8000

CMD ["uvicorn", "pacing.api:app", "--host", "0.0.0.0", "--port", "8000"]
