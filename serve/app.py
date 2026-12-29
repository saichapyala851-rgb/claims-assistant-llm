"""FastAPI inference server.

    MODEL_DIR=checkpoints/tiny uvicorn serve.app:app --port 8000
    curl -s localhost:8000/v1/generate -H 'content-type: application/json' \
         -d '{"prompt": "On Monday", "max_new_tokens": 40}'

If MODEL_S3_URI is set (for example s3://my-bucket/checkpoints/run-1/step-5000),
the checkpoint folder is downloaded to MODEL_DIR at startup, so a new model
ships without rebuilding the image.

/v1/ask answers with the generator chosen by LLM_PROVIDER (none, bedrock,
openai). The pilot uses bedrock with BEDROCK_MODEL_ID set.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownllm.checkpoint import load_checkpoint  # noqa: E402
from ownllm.generators import from_env as generator_from_env  # noqa: E402
from ownllm.rag import Retriever, answer, redact_pii  # noqa: E402

MODEL_DIR = os.environ.get("MODEL_DIR", "checkpoints/tiny")
MODEL_S3_URI = os.environ.get("MODEL_S3_URI")
DOCS_DIR = os.environ.get("DOCS_DIR", "docs/sample")
# In AWS the documents come from the private bucket, never from the image or git.
DOCS_S3_URI = os.environ.get("DOCS_S3_URI")
MAX_NEW_TOKENS_LIMIT = int(os.environ.get("MAX_NEW_TOKENS_LIMIT", "256"))

log = logging.getLogger("own-llm")
logging.basicConfig(level=logging.INFO)

state: dict = {}


def download_from_s3(uri: str, dest: str) -> None:
    import boto3  # only needed when MODEL_S3_URI is set

    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3")
    Path(dest).mkdir(parents=True, exist_ok=True)
    for name in ["model.pt", "config.json", "tokenizer.json", "meta.json"]:
        s3.download_file(bucket, f"{prefix.rstrip('/')}/{name}", str(Path(dest) / name))


def download_docs_from_s3(uri: str, dest: str) -> None:
    import boto3

    bucket, _, prefix = uri.removeprefix("s3://").partition("/")
    s3 = boto3.client("s3")
    Path(dest).mkdir(parents=True, exist_ok=True)
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith(".md"):
                s3.download_file(bucket, obj["Key"], str(Path(dest) / Path(obj["Key"]).name))


def load_model() -> None:
    if MODEL_S3_URI:
        download_from_s3(MODEL_S3_URI, MODEL_DIR)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    model, tokenizer, meta = load_checkpoint(MODEL_DIR)
    state.update(model=model, tokenizer=tokenizer, meta=meta)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if DOCS_S3_URI:
        download_docs_from_s3(DOCS_S3_URI, DOCS_DIR)
    if Path(DOCS_DIR).is_dir():
        state["retriever"] = Retriever.from_folder(DOCS_DIR)
    # LLM_PROVIDER=none (default) | bedrock | openai; see ownllm/generators.py
    state["generator"] = generator_from_env()
    try:
        load_model()
    except FileNotFoundError as exc:
        # Start anyway so /health can report the problem instead of crash-looping.
        state["error"] = f"model not found: {exc}"
    yield
    state.clear()


app = FastAPI(title="own-llm", version="0.1.0", lifespan=lifespan)


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(64, ge=1)
    temperature: float = Field(0.8, ge=0.0, le=2.0)
    top_k: int | None = Field(50, ge=1)
    top_p: float | None = Field(0.95, gt=0.0, le=1.0)
    seed: int | None = None


class GenerateResponse(BaseModel):
    text: str
    completion: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)


class Citation(BaseModel):
    n: int
    source: str
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: list[Citation]
    refused: bool


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):
    """Answer from the indexed documents, with citations, or refuse."""
    retriever = state.get("retriever")
    if retriever is None:
        raise HTTPException(status_code=503, detail="no documents indexed")
    generator = state.get("generator")
    result = answer(req.question, retriever, generator=generator)
    # Only the redacted question goes to the log.
    log.info(
        "ask q=%r refused=%s sources=%s",
        redact_pii(req.question),
        result["refused"],
        [c["source"] for c in result["citations"]],
    )
    return AskResponse(answer=result["answer"], citations=result["citations"], refused=result["refused"])


@app.get("/health")
def health():
    if "model" not in state:
        raise HTTPException(status_code=503, detail=state.get("error", "model not loaded"))
    return {"status": "ok", "params": state["model"].num_params(), "meta": state["meta"]}


@app.post("/v1/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if "model" not in state:
        raise HTTPException(status_code=503, detail=state.get("error", "model not loaded"))
    model, tok = state["model"], state["tokenizer"]
    block = model.cfg.block_size
    max_new = min(req.max_new_tokens, MAX_NEW_TOKENS_LIMIT, block - 1)
    prompt_ids = tok.encode(req.prompt)
    if not prompt_ids:
        raise HTTPException(status_code=400, detail="prompt encodes to zero tokens")
    prompt_ids = prompt_ids[-(block - max_new) :]  # keep the end of a long prompt
    gen = torch.Generator().manual_seed(req.seed) if req.seed is not None else None
    t0 = time.perf_counter()
    out = model.generate(
        torch.tensor([prompt_ids]),
        max_new_tokens=max_new,
        temperature=req.temperature,
        top_k=req.top_k,
        top_p=req.top_p,
        stop_id=tok.eot_id,
        generator=gen,
    )
    new_ids = out[0, len(prompt_ids) :].tolist()
    if new_ids and new_ids[-1] == tok.eot_id:
        new_ids = new_ids[:-1]
    completion = tok.decode(new_ids)
    return GenerateResponse(
        text=req.prompt + completion,
        completion=completion,
        prompt_tokens=len(prompt_ids),
        completion_tokens=len(new_ids),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )
