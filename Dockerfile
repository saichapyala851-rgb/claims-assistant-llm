# Serving image: CPU PyTorch + FastAPI. Small enough for ECS Fargate.
#   docker build -t own-llm:dev .
#   docker run --rm -p 8000:8000 own-llm:dev
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/checkpoints/tiny \
    DOCS_DIR=/app/docs/sample

WORKDIR /app

# CPU-only PyTorch keeps the image far smaller than the CUDA build.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY ownllm/ ownllm/
COPY serve/ serve/
# The toy checkpoint is baked in so the image runs on its own. In AWS, set
# MODEL_S3_URI and the server downloads the current model at startup instead.
COPY checkpoints/tiny/ checkpoints/tiny/
# Fictional sample documents only. Real client documents come from S3 at runtime.
COPY docs/sample/ docs/sample/

RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "8000"]
