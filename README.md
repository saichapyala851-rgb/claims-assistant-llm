# claims-assistant-llm

A document question-answering assistant for car servicing, insurance claims and
warranty claims, built from the ground up: our own tokenizer, transformer,
training loop, retrieval, inference API, eval gates, Docker image and CI.

Everything here runs on a laptop CPU in a few minutes. The product plan, design
and milestones are in the PRD (shared separately).

> No client data belongs in this repo. `docs/sample/` holds invented documents
> for a fictional company. Real documents live in the client's private S3 bucket.

## What's here

| Path | What it does |
| --- | --- |
| `ownllm/tokenizer.py` | Byte-level BPE tokenizer written from scratch (train, encode, decode, save) |
| `ownllm/model.py` | GPT-style decoder: RMSNorm, rotary embeddings, SwiGLU, weight tying, KV-cache sampling |
| `ownllm/data.py`, `scripts/train.py` | Batching and a training loop with warmup + cosine schedule, AdamW, grad clipping |
| `ownllm/rag.py` | Chunking by section, BM25 retrieval, refusal when documents don't cover a question, PII redaction, citations |
| `serve/app.py` | FastAPI: `POST /v1/ask`, `POST /v1/generate`, `GET /health` |
| `evals/run_evals.py` | Model gate: validation loss, generation smoke tests, speed; exit code 1 = reject |
| `evals/run_rag_evals.py` | Product gate: retrieval recall, refusal rate, PII leaks on a golden set |
| `Dockerfile` | CPU serving image, non-root, health check |
| `.github/workflows/ci.yml` | Secret scan, tests, CPU training smoke test, both eval gates, image build |

## Quick start (CPU)

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pytest -q                              # 12 tests
python scripts/make_tiny_data.py                 # synthetic training text
python scripts/train.py --out checkpoints/tiny   # about 30 seconds on 4 CPU cores
python evals/run_evals.py --ckpt checkpoints/tiny
python evals/run_rag_evals.py

uvicorn serve.app:app --port 8000
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How much is the deductible for a warranty repair?"}'
```

## Docker

```bash
docker build -t claims-assistant:dev .
docker run --rm -p 8000:8000 claims-assistant:dev
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_DIR` | `checkpoints/tiny` | Checkpoint folder for `/v1/generate` |
| `MODEL_S3_URI` | unset | Download the checkpoint from S3 at startup |
| `DOCS_DIR` | `docs/sample` | Folder of `.md` documents to index |
| `LLM_ENDPOINT` | unset | OpenAI-compatible completions server (for example vLLM) for grounded answers; unset = quote the best passage |
| `LLM_MODEL` | empty | Model name sent to `LLM_ENDPOINT` |

## Two model tracks

- **Track A (product):** an open-weight 7B to 8B instruct model behind `LLM_ENDPOINT`, answering only from retrieved passages, later LoRA fine-tuned on client-approved Q&A.
- **Track B (own model):** the tokenizer and decoder in `ownllm/`, scaled to 124M parameters with `GPTConfig.gpt2_small()` and trained on FineWeb-Edu. It replaces Track A only if it passes the same eval gates.

## Next steps

1. Hybrid retrieval: embeddings in PostgreSQL/pgvector next to BM25.
2. PDF and Word ingestion with page numbers.
3. vLLM serving for Track A, then a golden set of 300 questions written with the client.
4. CDK stack (S3, ECR, ECS Fargate, RDS, internal ALB) and blue/green deploys.
