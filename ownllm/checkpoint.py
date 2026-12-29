"""Save and load a model + tokenizer as one folder."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


def save_checkpoint(
    out_dir: str | Path, model: GPT, tokenizer: BPETokenizer, meta: dict | None = None
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(model.cfg.to_dict(), indent=2))
    tokenizer.save(out / "tokenizer.json")
    (out / "meta.json").write_text(json.dumps(meta or {}, indent=2))


def load_checkpoint(ckpt_dir: str | Path, device: str = "cpu") -> tuple[GPT, BPETokenizer, dict]:
    ckpt = Path(ckpt_dir)
    cfg = GPTConfig(**json.loads((ckpt / "config.json").read_text()))
    model = GPT(cfg)
    state = torch.load(ckpt / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device).eval()
    tokenizer = BPETokenizer.load(ckpt / "tokenizer.json")
    meta_path = ckpt / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return model, tokenizer, meta
