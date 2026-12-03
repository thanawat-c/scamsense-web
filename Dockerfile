FROM python:3.11-slim

# System dependencies for audio conversion and librosa
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface \
    PYTHONUNBUFFERED=1

WORKDIR $HOME/app

# Install CPU-only PyTorch first to keep image lightweight and fast to build
COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download Hugging Face models into the image for fast cold starts on Cloud
RUN python -c "from huggingface_hub import snapshot_download; \
    snapshot_download('thanawatcauynukul/scamsense-whisper-ct2'); \
    snapshot_download('thanawatcauynukul/scamsense-wangchanberta'); \
    snapshot_download('airesearch/wangchanberta-base-att-spm-uncased')"

# Copy application source files
COPY --chown=user app.py config.py ./
COPY --chown=user services ./services
COPY --chown=user static ./static
COPY --chown=user templates ./templates

EXPOSE 7860

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860"]
