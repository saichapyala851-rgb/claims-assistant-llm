import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ownllm.generators import bedrock_generator, from_env  # noqa: E402
from ownllm.rag import Retriever, answer  # noqa: E402


class FakeBedrock:
    def __init__(self):
        self.calls = []

    def converse(self, **kwargs):
        self.calls.append(kwargs)
        return {"output": {"message": {"content": [{"text": "The deductible is $100 per visit [1]."}]}}}


def test_bedrock_generator_sends_grounded_prompt_without_pii():
    fake = FakeBedrock()
    gen = bedrock_generator("example-model-id", client=fake)
    r = Retriever.from_folder(ROOT / "docs" / "sample")
    result = answer("Call me at (555) 123-4567. What is the warranty deductible?", r, generator=gen)
    assert not result["refused"]
    assert result["answer"].startswith("The deductible is $100")
    sent = fake.calls[0]
    assert sent["modelId"] == "example-model-id"
    prompt = sent["messages"][0]["content"][0]["text"]
    assert "Sources:" in prompt and "123-4567" not in prompt
    assert sent["inferenceConfig"]["temperature"] == 0.0


def test_refusal_never_calls_the_model():
    fake = FakeBedrock()
    r = Retriever.from_folder(ROOT / "docs" / "sample")
    result = answer(
        "Who won the basketball game last night?", r, generator=bedrock_generator("m", client=fake)
    )
    assert result["refused"] and fake.calls == []


def test_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    assert from_env() is None
    monkeypatch.setenv("LLM_PROVIDER", "bedrock")
    monkeypatch.delenv("BEDROCK_MODEL_ID", raising=False)
    with pytest.raises(RuntimeError):
        from_env()
