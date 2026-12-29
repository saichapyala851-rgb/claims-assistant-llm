"""API tests. They train a throwaway tiny checkpoint so they never depend on
the files in checkpoints/."""

import importlib
import sys
from pathlib import Path

import torch
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ownllm.checkpoint import save_checkpoint  # noqa: E402
from ownllm.model import GPT, GPTConfig  # noqa: E402
from ownllm.tokenizer import BPETokenizer  # noqa: E402


def make_client(tmp_path, monkeypatch, with_model=True):
    ckpt = tmp_path / "ckpt"
    if with_model:
        tok = BPETokenizer()
        tok.train("hello world, hello model. " * 30, vocab_size=280)
        model = GPT(GPTConfig(vocab_size=tok.vocab_size, block_size=32, n_layer=1, n_head=2, n_embd=16))
        save_checkpoint(ckpt, model, tok)
    monkeypatch.setenv("MODEL_DIR", str(ckpt))
    monkeypatch.delenv("MODEL_S3_URI", raising=False)
    import serve.app as app_module

    app_module = importlib.reload(app_module)
    return TestClient(app_module.app)


def test_health_and_generate(tmp_path, monkeypatch):
    torch.manual_seed(0)
    with make_client(tmp_path, monkeypatch) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/v1/generate", json={"prompt": "hello", "max_new_tokens": 10, "seed": 1})
        assert r.status_code == 200
        body = r.json()
        assert body["text"].startswith("hello")
        assert body["prompt_tokens"] >= 1
        assert 0 <= body["completion_tokens"] <= 10


def test_long_prompt_and_large_request_are_clamped(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch) as client:
        r = client.post("/v1/generate", json={"prompt": "hello world " * 100, "max_new_tokens": 500})
        assert r.status_code == 200


def test_missing_model_reports_503(tmp_path, monkeypatch):
    with make_client(tmp_path, monkeypatch, with_model=False) as client:
        assert client.get("/health").status_code == 503
        assert client.post("/v1/generate", json={"prompt": "hi"}).status_code == 503


def test_ask_answers_with_citation_or_refuses(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCS_DIR", str(ROOT / "docs" / "sample"))
    with make_client(tmp_path, monkeypatch) as client:
        r = client.post("/v1/ask", json={"question": "How much is the deductible for a warranty repair?"})
        body = r.json()
        assert r.status_code == 200 and not body["refused"]
        assert body["citations"][0]["source"] == "extended_warranty > Deductible"
        assert "$100" in body["answer"]
        r = client.post("/v1/ask", json={"question": "Who won the basketball game last night?"})
        assert r.json()["refused"] is True
