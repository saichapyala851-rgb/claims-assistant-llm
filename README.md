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
| `ownllm/generators.py` | Swappable answer generators: none, Amazon Bedrock, OpenAI-compatible (vLLM) |
| `infra/` | CDK (Python) pilot stack: private KMS bucket, ECS Fargate API, locked-down load balancer, Bedrock access, budget alert |
| `.github/workflows/ci.yml` | Secret scan, tests, CPU training smoke test, both eval gates, CDK synth checks, image build |

## Quick start (CPU)

```bash
python -m venv .venv && . .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pytest -q                              # 15 tests (infra has 5 more)
python scripts/make_tiny_data.py                 # synthetic training text
python scripts/train.py --out checkpoints/tiny   # about 30 seconds on 4 CPU cores
python evals/run_evals.py --ckpt checkpoints/tiny
python evals/run_rag_evals.py

uvicorn serve.app:app --port 8000
curl -s localhost:8000/v1/ask -H 'content-type: application/json' \
  -d '{"question": "How much is the deductible for a warranty repair?"}'
```

Coding standards and the lint commands are in [CONTRIBUTING.md](CONTRIBUTING.md).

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
| `DOCS_S3_URI` | unset | In AWS: download `.md` documents from this S3 prefix at startup |
| `LLM_PROVIDER` | `none` | `none` quotes the best passage; `bedrock` calls a Bedrock model; `openai` calls an OpenAI-compatible server such as vLLM |
| `BEDROCK_MODEL_ID` | unset | Bedrock model for `LLM_PROVIDER=bedrock` (enable it in the Bedrock console first) |
| `LLM_ENDPOINT`, `LLM_MODEL` | unset | Server and model name for `LLM_PROVIDER=openai` |

## AWS pilot (not deployed yet)

Step-by-step launch, including account security and Bedrock access: [LAUNCH.md](LAUNCH.md).

The pilot model is Qwen3 Next 80B A3B on Bedrock (`qwen.qwen3-next-80b-a3b`,
Apache 2.0, set in `infra/cdk.json`; enable it in the Bedrock console first).
Gemma 4 31B is a later comparison: it needs a chat-completions client for the
`bedrock-mantle` endpoint because it doesn't support Converse.

The pilot runs the API on ECS Fargate and the model on Amazon Bedrock, for
roughly $60 to $70 a month plus Bedrock's per-request charge.

```bash
cd infra && pip install -r requirements.txt
npx cdk synth -c allowedCidr=203.0.113.0/24
# Deploy only after the budget and the account are agreed:
npx cdk deploy -c allowedCidr=<office or VPN range> \
  -c certificateArn=<ACM cert> -c budgetEmail=<you>
aws s3 cp docs/ s3://<DocsBucket>/docs/ --recursive   # the client's documents, never git
```

Before real customer data: set `certificateArn` (HTTPS) and `natGateway=true`
(tasks get no public IP; about $33 a month more).

## Two model tracks

- **Track A (product):** a model on Amazon Bedrock for the pilot, answering only from retrieved passages; later an open-weight model on your own GPU (vLLM, `LLM_PROVIDER=openai`), LoRA fine-tuned on client-approved Q&A.
- **Track B (own model):** the tokenizer and decoder in `ownllm/`, scaled to 124M parameters with `GPTConfig.gpt2_small()` and trained on FineWeb-Edu. It replaces Track A only if it passes the same eval gates.

## Next steps

1. Hybrid retrieval: embeddings in PostgreSQL/pgvector next to BM25.
2. PDF and Word ingestion with page numbers.
3. Golden set of 300 questions written with the client; run it against the Bedrock model.
4. Deploy the CDK pilot stack once approved; later RDS/pgvector, NAT, blue/green deploys.
