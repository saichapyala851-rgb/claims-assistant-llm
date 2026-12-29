"""Train a tokenizer and a tiny GPT on a text file, then save a checkpoint.

Toy run on CPU (about a minute):
    python scripts/train.py --data data/tiny.txt --out checkpoints/tiny

The same loop scales to the real run: point --data at the token shards,
use --preset gpt2-small, a GPU device, bf16 autocast and torch.compile.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownllm.checkpoint import save_checkpoint  # noqa: E402
from ownllm.data import encode_documents, evaluate_loss, get_batch, train_val_split  # noqa: E402
from ownllm.model import GPT, GPTConfig  # noqa: E402
from ownllm.tokenizer import BPETokenizer  # noqa: E402


def lr_at(step: int, max_steps: int, base_lr: float, warmup: int) -> float:
    """Linear warmup, then cosine decay to 10% of the base rate."""
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return base_lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/tiny.txt")
    p.add_argument("--out", default="checkpoints/tiny")
    p.add_argument("--vocab-size", type=int, default=512)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    text = Path(args.data).read_text(encoding="utf-8")

    t0 = time.time()
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=args.vocab_size)
    ids = encode_documents(tokenizer, text)
    train_ids, val_ids = train_val_split(ids)
    print(
        f"tokenizer: vocab {tokenizer.vocab_size}, {len(text):,} chars -> {len(ids):,} tokens "
        f"({len(text) / len(ids):.2f} chars/token) in {time.time() - t0:.1f}s"
    )

    cfg = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
    )
    model = GPT(cfg).to(args.device)
    print(f"model: {model.num_params():,} parameters on {args.device}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    gen = torch.Generator().manual_seed(args.seed)
    first_loss = None
    t0 = time.time()
    for step in range(args.steps):
        model.train()
        lr = lr_at(step, args.steps, args.lr, warmup=max(1, args.steps // 20))
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train_ids, args.batch_size, args.block_size, gen)
        _, loss = model(x.to(args.device), y.to(args.device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if first_loss is None:
            first_loss = loss.item()
        if step % args.eval_every == 0 or step == args.steps - 1:
            val = evaluate_loss(model, val_ids.to(args.device), args.block_size)
            print(f"step {step:4d} | train loss {loss.item():.3f} | val loss {val:.3f} | lr {lr:.2e}")

    val_loss = evaluate_loss(model, val_ids.to(args.device), args.block_size)
    print(
        f"done in {time.time() - t0:.1f}s: train loss {first_loss:.3f} -> {loss.item():.3f}, "
        f"val loss {val_loss:.3f}"
    )
    save_checkpoint(
        args.out,
        model.cpu(),
        tokenizer,
        meta={
            "steps": args.steps,
            "first_train_loss": first_loss,
            "final_train_loss": loss.item(),
            "val_loss": val_loss,
            "data": str(args.data),
        },
    )
    print(f"saved checkpoint to {args.out}")


if __name__ == "__main__":
    main()
