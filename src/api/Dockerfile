FROM python:3.11-slim-bookworm

ARG INSTALL_CANDIDATE_STACK=false

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY requirements-api.txt requirements-inference.txt requirements-phase3-monitoring.txt /app/
RUN python -m pip install -r requirements-api.txt -r requirements-phase3-monitoring.txt \
    && if [ "$INSTALL_CANDIDATE_STACK" = "true" ]; then \
        python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu \
        && python -m pip install sentence-transformers==6.3.0 transformers==5.24.1 huggingface-hub==2.5.0 safetensors==0.8.0 xgboost==3.2.0; \
    fi \
    && python -m pip check \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /runtime/models /runtime/governance /runtime/monitoring/references \
    && chown -R app:app /runtime
COPY --chown=app:app params.yaml /app/
COPY --chown=app:app src/__init__.py /app/src/
COPY --chown=app:app src/api/ /app/src/api/
COPY --chown=app:app src/inference/__init__.py src/inference/predict.py /app/src/inference/
COPY --chown=app:app src/utils/__init__.py src/utils/phase2_common.py /app/src/utils/
COPY --chown=app:app src/governance/ /app/src/governance/
COPY --chown=app:app src/monitoring/ /app/src/monitoring/
COPY --chown=app:app src/models/__init__.py /app/src/models/
COPY --chown=app:app src/models/phase3/ /app/src/models/phase3/
# Compatibility implementations are loaded only from the verified private bundle.
COPY --chown=app:app src/features/__init__.py /app/src/features/
USER app
EXPOSE 8000
# Bind to the container interface; host/port/worker settings otherwise come from params.yaml.
CMD ["python", "src/api/container.py"]
