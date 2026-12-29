"""Document question answering: chunk, index, retrieve, cite.

Version 1 uses BM25 keyword search in pure Python so the whole pipeline runs
with no extra services. The PRD's next step swaps in hybrid search (BM25 plus
embeddings in PostgreSQL/pgvector) behind the same `Retriever.search` method.

Documents are Markdown-ish text files. Lines starting with "#" are section
headings, and each chunk remembers its document, section and position so
answers can cite their source.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

WORD = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "be",
        "by",
        "with",
        "my",
        "me",
        "i",
        "do",
        "does",
        "can",
        "what",
        "how",
        "when",
        "it",
        "this",
        "that",
        "if",
        "at",
        "as",
        "from",
        "your",
        "you",
        "our",
        "we",
        "not",
        "any",
        "will",
        "would",
        "should",
    ]
)

# Patterns for personal data we never want in logs. Deliberately broad:
# a false positive only hides a token in a log line.
PII_PATTERNS = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("VIN", re.compile(r"\b[A-HJ-NPR-Z0-9]{17}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")),
    ("NUMBER", re.compile(r"\b\d{8,}\b")),  # account, policy, card-like numbers
]


PII_PLACEHOLDER = re.compile(r"\[(?:EMAIL|SSN|VIN|PHONE|NUMBER)\]")


def redact_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS:
        text = pattern.sub(f"[{label}]", text)
    return text


def terms(text: str) -> list[str]:
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


@dataclass
class Chunk:
    doc: str
    section: str
    text: str
    index: int
    tokens: list[str] = field(default_factory=list, repr=False)

    @property
    def citation(self) -> str:
        return f"{self.doc} > {self.section}"


def chunk_document(name: str, text: str, max_words: int = 120) -> list[Chunk]:
    """Split on section headings, then into pieces of at most `max_words`."""
    chunks: list[Chunk] = []
    section = "Introduction"
    buffer: list[str] = []

    def flush() -> None:
        words = " ".join(buffer).split()
        for start in range(0, len(words), max_words):
            piece = " ".join(words[start : start + max_words])
            if piece:
                chunks.append(Chunk(name, section, piece, len(chunks)))
        buffer.clear()

    for line in text.splitlines():
        if line.startswith("#"):
            flush()
            section = line.lstrip("#").strip() or section
        elif line.strip():
            buffer.append(line.strip())
    flush()
    return chunks


class Retriever:
    """BM25 over chunks. k1 and b are the usual defaults."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        for c in chunks:
            # Section titles carry a lot of meaning, so they count toward the match.
            c.tokens = terms(c.section + " " + c.text)
        self.avg_len = sum(len(c.tokens) for c in chunks) / max(1, len(chunks))
        df: Counter[str] = Counter()
        for c in chunks:
            df.update(set(c.tokens))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    @classmethod
    def from_folder(cls, folder: str | Path) -> Retriever:
        chunks: list[Chunk] = []
        for path in sorted(Path(folder).glob("*.md")):
            chunks.extend(chunk_document(path.stem, path.read_text(encoding="utf-8")))
        return cls(chunks)

    def coverage(self, query: str) -> float:
        """Share of the query's weight (by idf) made of words the documents
        contain. A question mostly about things the documents never mention
        ("who won the game last night?") scores low and is refused."""
        q = set(terms(query))
        if not q:
            return 0.0
        unseen_idf = math.log(1 + (len(self.chunks) + 0.5) / 0.5)
        total = sum(self.idf.get(t, unseen_idf) for t in q)
        known = sum(self.idf[t] for t in q if t in self.idf)
        return known / total

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = terms(query)
        scored = []
        for c in self.chunks:
            tf = Counter(c.tokens)
            score = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                norm = (
                    f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * len(c.tokens) / self.avg_len))
                )
                score += self.idf.get(t, 0.0) * norm
            if score > 0:
                scored.append((c, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


REFUSAL = "I can't answer that from the documents I have. Please check with a claims specialist."
DISCLAIMER = "This explains the documents; it is not a claim decision."


def build_prompt(question: str, passages: list[Chunk]) -> str:
    """Grounded prompt for an instruct model (Track A). The tiny toy model
    can't follow it, which is why `answer` falls back to quoting passages."""
    sources = "\n\n".join(f"[{i + 1}] ({c.citation})\n{c.text}" for i, c in enumerate(passages))
    return (
        "Answer the customer's question using only the sources below. "
        "Cite sources like [1]. If the sources don't answer it, say you can't answer.\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}\nAnswer:"
    )


def answer(
    question: str,
    retriever: Retriever,
    generator=None,
    k: int = 3,
    min_score: float = 2.0,
    min_coverage: float = 0.4,
) -> dict:
    """Retrieve, then answer with citations or refuse.

    `generator` is any callable prompt -> text (for example a vLLM client for
    the Track A model). Without one, the answer is the best passage quoted
    verbatim, which is always faithful and good enough to test the pipeline.
    """
    # Search with personal data removed: it never helps find a policy clause,
    # and it must not reach the model or the logs.
    query = PII_PLACEHOLDER.sub(" ", redact_pii(question))
    hits = retriever.search(query, k=k)
    coverage = retriever.coverage(query)
    if not hits or hits[0][1] < min_score or coverage < min_coverage:
        top = round(hits[0][1], 2) if hits else 0.0
        return {
            "answer": REFUSAL,
            "citations": [],
            "refused": True,
            "top_score": top,
            "coverage": round(coverage, 2),
        }
    passages = [c for c, _ in hits]
    if generator is not None:
        text = generator(build_prompt(redact_pii(question), passages))
    else:
        text = f"{passages[0].text} [1]"
    return {
        "answer": f"{text}\n\n{DISCLAIMER}",
        "citations": [
            {"n": i + 1, "source": c.citation, "score": round(s, 2)} for i, (c, s) in enumerate(hits)
        ],
        "refused": False,
        "top_score": round(hits[0][1], 2),
        "coverage": round(coverage, 2),
    }
