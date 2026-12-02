FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    BACKEND_URL=http://backend:8000

WORKDIR /app

# Install only the MLOps dashboard runtime dependencies, never ML/training packages.
COPY mlops_dashboard/requirements.txt /app/mlops_dashboard/requirements.txt
RUN python -m pip install --no-cache-dir -r mlops_dashboard/requirements.txt \
    && useradd --create-home --uid 10001 app

# Explicit copies keep tests, secrets, and ML artifacts out of the runtime image.
COPY --chown=app:app mlops_dashboard/__init__.py mlops_dashboard/app.py mlops_dashboard/views.py \
    mlops_dashboard/api_client.py mlops_dashboard/config.py mlops_dashboard/params.yaml /app/mlops_dashboard/

USER app
EXPOSE 8502

# Liveness of Streamlit only; administrative views remain behind the server-side access gate.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8502/_stcore/health', timeout=3); assert r.status == 200"

CMD ["python", "-m", "streamlit", "run", "mlops_dashboard/app.py", "--server.address=0.0.0.0", "--server.port=8502"]
