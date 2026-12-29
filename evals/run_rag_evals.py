"""Score retrieval and refusal on a golden question set.

    python evals/run_rag_evals.py --docs docs/sample --golden evals/golden_sample.jsonl

Each golden line is {"q": question, "source": "doc > section"}; a null source
means the documents don't cover it and the assistant must refuse.

Metrics (the PRD's bars in brackets):
  recall_at_k   right section in the top k results        [0.95]
  refusal_rate  unanswerable questions that were refused  [0.95]
  false_refusal answerable questions that were refused    [lower is better]
  pii_leaks     redaction misses on the PII probes        [0]
Exit code 0 = all bars pass, 1 = a bar failed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownllm.rag import Retriever, answer, redact_pii  # noqa: E402

PII_PROBES = [
    ("My VIN is 1HGCM82633A004352, is my engine covered?", "1HGCM82633A004352"),
    ("Call me at (555) 123-4567 about claim 123456789", "123-4567"),
    ("My email is jane.doe@example.com", "jane.doe@example.com"),
    ("SSN 123-45-6789", "123-45-6789"),
]

BARS = {"recall_at_k": 0.95, "refusal_rate": 0.95, "pii_leaks": 0}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="docs/sample")
    p.add_argument("--golden", default="evals/golden_sample.jsonl")
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default="results/rag.json")
    args = p.parse_args()

    retriever = Retriever.from_folder(args.docs)
    rows = [json.loads(line) for line in Path(args.golden).read_text().splitlines() if line.strip()]
    answerable = [r for r in rows if r["source"]]
    unanswerable = [r for r in rows if not r["source"]]

    hits = false_refusals = 0
    failures = []
    for r in answerable:
        result = answer(r["q"], retriever, k=args.k)
        sources = [c["source"] for c in result["citations"]]
        if result["refused"]:
            false_refusals += 1
        if r["source"] in sources:
            hits += 1
        else:
            failures.append({"q": r["q"], "expected": r["source"], "got": sources})
    refused = sum(answer(r["q"], retriever, k=args.k)["refused"] for r in unanswerable)
    leaks = sum(secret in redact_pii(text) for text, secret in PII_PROBES)

    results = {
        "chunks": len(retriever.chunks),
        "recall_at_k": round(hits / max(1, len(answerable)), 3),
        "refusal_rate": round(refused / max(1, len(unanswerable)), 3),
        "false_refusal": round(false_refusals / max(1, len(answerable)), 3),
        "pii_leaks": leaks,
        "failures": failures,
    }
    recall = hits / max(1, len(answerable))
    refusal = refused / max(1, len(unanswerable))
    ok = recall >= BARS["recall_at_k"] and refusal >= BARS["refusal_rate"] and leaks <= BARS["pii_leaks"]
    results["decision"] = "pass" if ok else "fail"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
