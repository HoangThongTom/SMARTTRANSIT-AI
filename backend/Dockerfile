FROM python:3.11-slim

WORKDIR /app

# System deps (curl cần cho healthcheck của docker-compose)
RUN apt-get update && apt-get install -y \
    curl \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy source (build context là thư mục gốc project)
COPY backend /app/backend
COPY ai_core /app/ai_core
COPY database /app/database
COPY shared /app/shared

WORKDIR /app/backend

ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
