# 1. Base image: Python compatible with scikit-learn 1.9.1 / streamlit 1.66.1
FROM python:3.12-slim

# Cleaner Python/pip behaviour inside the container
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# 2. Working directory inside the image
WORKDIR /app

# 3. Install pinned dependencies first (this layer is cached between builds
#    as long as requirements.txt does not change)
COPY requirements.txt .
RUN pip install -r requirements.txt

# 4. Copy the trained model and the Streamlit app
#    -> /app/model.joblib and /app/app/{app.py,predict.py}
COPY model.joblib .
COPY app/ ./app/

# Run as a non-root user
RUN useradd --create-home appuser
USER appuser

# 5. Document the port Streamlit listens on
EXPOSE 8501

# Lets `docker ps` show whether the app is healthy
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# 6. Start the app; 0.0.0.0 makes it reachable from outside the container
CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
