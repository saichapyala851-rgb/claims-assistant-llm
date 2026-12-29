"""Byte-level BPE tokenizer, written from scratch.

Text is first split into chunks (words, numbers, punctuation, spaces) with a
GPT-2 style regex, each chunk is turned into UTF-8 bytes (ids 0-255), and then
the most frequent neighbouring pair of ids is merged into a new id, over and
over, until the vocabulary reaches the size you asked for.

Because the base vocabulary is all 256 byte values, any string can be encoded:
there is no "unknown token".
"""

from __future__ import annotations

import json
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path

# Same idea as GPT-2's pre-tokenizer: keep a leading space with the word after it.
SPLIT_PATTERN = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")

SPECIAL_TOKENS = ["<|endoftext|>"]


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Replace every occurrence of `pair` in `ids` with `new_id`."""
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._cache: dict[str, list[int]] = {}

    # ---------------------------------------------------------------- training
    def train(self, text: str, vocab_size: int, verbose: bool = False) -> None:
        n_special = len(SPECIAL_TOKENS)
        if vocab_size < 256 + n_special:
            raise ValueError("vocab_size must be at least 256 + number of special tokens")
        num_merges = vocab_size - 256 - n_special

        # Count each distinct chunk once, so training cost depends on the
        # number of distinct words, not on the length of the text.
        chunk_counts = Counter(SPLIT_PATTERN.findall(text))
        words = {chunk: list(chunk.encode("utf-8")) for chunk in chunk_counts}

        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for chunk, ids in words.items():
                weight = chunk_counts[chunk]
                for pair in pairwise(ids):
                    pair_counts[pair] += weight
            if not pair_counts:
                break  # nothing left to merge
            best = max(pair_counts, key=lambda p: pair_counts[p])
            new_id = 256 + step
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            for chunk, ids in words.items():
                words[chunk] = _merge(ids, best, new_id)
            if verbose and step % 50 == 0:
                print(f"merge {step}: {best} -> {new_id} {self.vocab[new_id]!r}")

        next_id = 256 + len(self.merges)
        self.special = {tok: next_id + i for i, tok in enumerate(SPECIAL_TOKENS)}
        self._cache.clear()

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special)

    @property
    def eot_id(self) -> int:
        return self.special["<|endoftext|>"]

    # -------------------------------------------------------- encode / decode
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # Apply the merge that was learned earliest (lowest new id) first.
            candidates = [p for p in pairwise(ids) if p in self.merges]
            if not candidates:
                break
            pair = min(candidates, key=lambda p: self.merges[p])
            ids = _merge(ids, pair, self.merges[pair])
        if len(self._cache) < 100_000:
            self._cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in SPLIT_PATTERN.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int]) -> str:
        inverse_special = {v: k for k, v in self.special.items()}
        parts: list[bytes] = []
        for i in ids:
            if i in inverse_special:
                parts.append(inverse_special[i].encode("utf-8"))
            else:
                parts.append(self.vocab[i])
        return b"".join(parts).decode("utf-8", errors="replace")

    # ------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> None:
        data = {
            "type": "byte-bpe",
            "merges": [[a, b, new_id] for (a, b), new_id in self.merges.items()],
            "special": self.special,
        }
        Path(path).write_text(json.dumps(data))

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        data = json.loads(Path(path).read_text())
        tok = cls()
        for a, b, new_id in data["merges"]:
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok.special = {k: int(v) for k, v in data["special"].items()}
        return tok
