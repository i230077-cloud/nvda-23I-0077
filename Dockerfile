FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/i230077-cloud/nvda-23I-0077" \
      org.opencontainers.image.description="NVDA Market Intelligence - MLOps open lab service"
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 MLFLOW_DISABLE_AGENT_HINT=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends make && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install -r requirements.txt && pip install pytest httpx
COPY src ./src
COPY tests ./tests
COPY mock_market ./mock_market
COPY Makefile pytest.ini ./
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "src.api:app_factory", "--factory", "--host", "0.0.0.0", "--port", "8000"]
