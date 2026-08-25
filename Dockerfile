FROM python:3.11-slim

WORKDIR /app

ENV HF_ENDPOINT=https://hf-mirror.com \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir tensorflow-cpu==2.16.2 tf-keras==2.16.0 sentence-transformers==3.2.1 simpletransformers==0.70.0

COPY . .

CMD ["python", "-m", "pytest", "-q"]
