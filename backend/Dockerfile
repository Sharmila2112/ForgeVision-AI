# Backend image for the ForgeVision API. Build from the repository root (see docker-compose.yml):
#   docker build -f backend/Dockerfile .
#
# INSTALL_ML=1 (default) adds PyTorch (CPU build only) and the forgevision_ml package so the API can
# run trained models. INSTALL_ML=0 builds an API-only image; the API then reports models as unavailable.
# Trained models are NOT baked into the image: they are mounted read-only at /app/models.
FROM python:3.12-slim

ARG INSTALL_ML=1

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/forgevision \
    FV_MODEL_DIR=/app/models \
    FV_STORAGE_DIR=/app/data \
    FV_KNOWLEDGE_DIR=/app/knowledge

WORKDIR /app

# CPU-only PyTorch. The default PyPI wheel pulls in several gigabytes of CUDA libraries this project never uses.
# Pins must match ml/requirements.txt.
RUN if [ "$INSTALL_ML" = "1" ]; then \
      pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
      && pip install numpy==2.5.5 scikit-learn==1.9.1 pillow==13.0.0 PyYAML==6.0.4 ; \
    fi

# Installed after the (large, rarely changing) PyTorch layer so editing requirements does not re-download torch.
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY ml/forgevision_ml /opt/forgevision/forgevision_ml
COPY backend/app ./app
COPY backend/migrations ./migrations
COPY backend/alembic.ini ./alembic.ini
COPY backend/knowledge ./knowledge
COPY backend/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN useradd --create-home --uid 1000 appuser \
 && mkdir -p /app/data /app/models \
 && chown -R appuser:appuser /app/data
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3)"

ENTRYPOINT ["sh", "/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
