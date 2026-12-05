FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf

# Tesseract language data for OCR of scanned PDFs and photos (PyMuPDF bundles the engine).
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng     && rm -rf /var/lib/apt/lists/*

# CPU-only torch first (the default wheel pulls ~2 GB of CUDA libraries).
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt

# Bake the embedding model into the image so containers run offline.
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5')"
ENV HF_HUB_OFFLINE=1

COPY app ./app
COPY scripts ./scripts
COPY tests ./tests
COPY pytest.ini ./
# Data: manifests, processed corpus, labelled claims + evaluation reports, and the
# prebuilt demo index (copied into data/ on first start by docker/entrypoint.sh).
COPY data/manifests ./data/manifests
COPY data/processed ./data/processed
COPY data/evaluation ./data/evaluation
COPY data/demo ./data/demo
COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000 8501
ENTRYPOINT ["/entrypoint.sh"]
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
