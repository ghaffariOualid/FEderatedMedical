FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install torch separately via direct link (faster, CPU-only version)
RUN pip install --no-cache-dir --default-timeout=1000 --retries 5 \
    torch --index-url https://download.pytorch.org/whl/cpu

# Copy and install remaining requirements
COPY requirements.txt .
RUN pip install --no-cache-dir --default-timeout=1000 \
    --retries 5 \
    -r requirements.txt

# Copy source code
COPY src/ src/
COPY .env* ./

# Default command (can be overridden)
CMD ["python", "-m", "src.server.server"]
