FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir --upgrade pip setuptools wheel

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    numpy==1.24.3 \
    scipy==1.11.4

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    transformers==4.36.0 \
    tokenizers==0.15.0 \
    sentencepiece==0.1.99

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    peft==0.7.0 \
    datasets==2.14.0 \
    accelerate==0.24.0

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    tenseal==0.3.16

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    kafka-python==2.0.2 \
    flwr==1.8.0

RUN pip install --no-cache-dir --default-timeout=2000 --retries 10 \
    rouge-score==0.1.2 \
    scikit-learn==1.3.2 \
    safetensors==0.4.0 \
    psutil==5.9.6

COPY src/ src/

ENV PYTHONUNBUFFERED=1
ENV TRANSFORMERS_CACHE=/app/.cache
ENV NUMEXPR_MAX_THREADS=4

CMD ["python", "-m", "src.orchestration.flower_server"]
CMD ["python", "-m", "src.server.server"]
