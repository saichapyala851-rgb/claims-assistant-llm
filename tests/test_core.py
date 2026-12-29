import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownllm.data import get_batch  # noqa: E402
from ownllm.model import GPT, GPTConfig  # noqa: E402
from ownllm.tokenizer import BPETokenizer  # noqa: E402

SAMPLE = "Hello world. Hello there, world! The cat sat on the mat. Ünïcödé ok? 12345 " * 20


def test_tokenizer_round_trip(tmp_path):
    tok = BPETokenizer()
    tok.train(SAMPLE, vocab_size=300)
    assert tok.vocab_size == 300
    for text in [SAMPLE, "never seen before 😀", ""]:
        assert tok.decode(tok.encode(text)) == text
    tok.save(tmp_path / "tok.json")
    again = BPETokenizer.load(tmp_path / "tok.json")
    assert again.encode(SAMPLE) == tok.encode(SAMPLE)
    assert len(tok.encode(SAMPLE)) < len(SAMPLE.encode("utf-8"))  # merges compress


def test_model_shapes():
    cfg = GPTConfig(vocab_size=100, block_size=32, n_layer=2, n_head=2, n_embd=32)
    model = GPT(cfg)
    x = torch.randint(0, 100, (3, 16))
    logits, loss = model(x, x)
    assert logits.shape == (3, 16, 100)
    assert loss.item() > 0


def test_kv_cache_matches_full_recompute():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=50, block_size=40, n_layer=2, n_head=2, n_embd=32)
    model = GPT(cfg)
    prompt = torch.randint(0, 50, (1, 5))
    with_cache = model.generate(prompt, max_new_tokens=20, temperature=0.0, use_cache=True)
    without = model.generate(prompt, max_new_tokens=20, temperature=0.0, use_cache=False)
    assert torch.equal(with_cache, without)


def test_training_reduces_loss():
    torch.manual_seed(0)
    data = torch.arange(10).repeat(50)  # a simple repeating pattern
    cfg = GPTConfig(vocab_size=10, block_size=16, n_layer=2, n_head=2, n_embd=32)
    model = GPT(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(60):
        x, y = get_batch(data, 8, 16)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5
