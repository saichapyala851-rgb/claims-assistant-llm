"""Turn text into token ids and sample random training batches.

For the toy run everything fits in memory. For the real run, the same idea
works on binary shards of uint16 token ids read with numpy.memmap.
"""

from __future__ import annotations

import torch

from .tokenizer import BPETokenizer


def encode_documents(tokenizer: BPETokenizer, text: str, doc_separator: str = "\n\n") -> torch.Tensor:
    """Encode each document and put an end-of-text token after it."""
    ids: list[int] = []
    for doc in text.split(doc_separator):
        doc = doc.strip()
        if doc:
            ids.extend(tokenizer.encode(doc))
            ids.append(tokenizer.eot_id)
    return torch.tensor(ids, dtype=torch.long)


def train_val_split(ids: torch.Tensor, val_fraction: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    n_val = max(1, int(len(ids) * val_fraction))
    return ids[:-n_val], ids[-n_val:]


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, generator: torch.Generator | None = None):
    """Random windows of `block_size` tokens; targets are the inputs shifted by one."""
    block_size = min(block_size, len(data) - 1)
    starts = torch.randint(0, len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    return x, y


@torch.no_grad()
def evaluate_loss(model, data: torch.Tensor, block_size: int, max_windows: int = 64) -> float:
    """Average next-token loss over consecutive windows of held-out data."""
    model.eval()
    block_size = min(block_size, len(data) - 1)
    losses = []
    for i, start in enumerate(range(0, len(data) - block_size, block_size)):
        if i >= max_windows:
            break
        x = data[start : start + block_size].unsqueeze(0)
        y = data[start + 1 : start + 1 + block_size].unsqueeze(0)
        _, loss = model(x, y)
        losses.append(loss.item())
    return sum(losses) / max(1, len(losses))
