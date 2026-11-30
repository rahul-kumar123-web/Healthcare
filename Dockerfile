
FROM python:3.11-slim

# Environment configuration
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV DEPLOYMENT_MODE=cloud
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV TOKENIZERS_PARALLELISM=false
ENV STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# System dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 user

USER user

ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install Python dependencies
COPY --chown=user:user requirements.txt .

RUN pip install --no-cache-dir --upgrade pip

# Install CPU-only PyTorch
RUN pip install --no-cache-dir torch==2.15.0 \
    --index-url https://download.pytorch.org/whl/cpu

# Install remaining dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY --chown=user:user . .

# Hugging Face Spaces port
EXPOSE 7860

# Download models and start application
CMD ["sh", "-c", "python deployment/download_cloud_models.py && exec streamlit run app/app.py --server.address=0.0.0.0 --server.port=7860 --server.headless=true"]
