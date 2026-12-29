"""Score a checkpoint and decide whether it may replace the serving model.

    python evals/run_evals.py --ckpt checkpoints/tiny --data data/tiny.txt \
        --out results/tiny.json [--baseline results/serving.json]

What runs today (CPU, seconds):
  1. validation loss and perplexity on held-out text
  2. generation smoke tests: fixed prompts must produce non-empty, non-looping text
  3. a latency check: tokens per second for greedy decoding

What plugs in later (stub below): public benchmarks through EleutherAI's
lm-evaluation-harness (HellaSwag, ARC-Easy, PIQA, LAMBADA) once the model is
exported to the Hugging Face format.

Exit code 0 = candidate (passes and is no worse than the baseline),
exit code 1 = reject. CI and the deploy pipeline read that exit code.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ownllm.checkpoint import load_checkpoint  # noqa: E402
from ownllm.data import encode_documents, evaluate_loss, train_val_split  # noqa: E402

SMOKE_PROMPTS = ["On Monday", "Asha walked to", "\"Hello,", "Then Ben went"]


def eval_val_loss(model, tok, data_path: str) -> dict:
    ids = encode_documents(tok, Path(data_path).read_text(encoding="utf-8"))
    _, val = train_val_split(ids)  # same split as training: the last 10%
    loss = evaluate_loss(model, val, model.cfg.block_size)
    return {"val_loss": round(loss, 4), "perplexity": round(math.exp(loss), 2)}


def is_looping(ids: list[int], ngram: int = 4, max_repeats: int = 6) -> bool:
    grams = [tuple(ids[i : i + ngram]) for i in range(len(ids) - ngram + 1)]
    return any(grams.count(g) > max_repeats for g in set(grams))


def eval_smoke(model, tok, max_new_tokens: int = 40) -> dict:
    cases = []
    for prompt in SMOKE_PROMPTS:
        ids = tok.encode(prompt)
        out = model.generate(torch.tensor([ids]), max_new_tokens=max_new_tokens, temperature=0.0)
        new = out[0, len(ids) :].tolist()
        text = tok.decode([i for i in new if i != tok.eot_id])
        ok = bool(text.strip()) and not is_looping(new)
        cases.append({"prompt": prompt, "completion": text, "pass": ok})
    return {"smoke_pass_rate": sum(c["pass"] for c in cases) / len(cases), "smoke_cases": cases}


def eval_speed(model, tok, n_tokens: int = 64) -> dict:
    ids = torch.tensor([tok.encode("On Monday")])
    t0 = time.perf_counter()
    out = model.generate(ids, max_new_tokens=n_tokens, temperature=0.0)
    elapsed = time.perf_counter() - t0
    produced = out.shape[1] - ids.shape[1]
    return {"tokens_per_second": round(produced / elapsed, 1)}


def eval_public_benchmarks(ckpt: str) -> dict:
    """Stub for week 3.

    Plan: export the checkpoint to the Hugging Face Llama format (RMSNorm,
    RoPE and SwiGLU already match it), then run for example:
        lm_eval --model hf --model_args pretrained=<export dir> \
                --tasks hellaswag,arc_easy,piqa,lambada_openai --batch_size 32
    and copy the accuracy numbers into the returned dict.
    """
    return {"public_benchmarks": "not run yet"}


def decide(results: dict, baseline: dict | None, min_smoke: float = 0.75) -> tuple[bool, list[str]]:
    reasons = []
    if results["smoke_pass_rate"] < min_smoke:
        reasons.append(f"smoke pass rate {results['smoke_pass_rate']:.2f} below {min_smoke}")
    if baseline and results["val_loss"] > baseline["val_loss"] + 1e-6:
        reasons.append(f"val loss {results['val_loss']} worse than serving {baseline['val_loss']}")
    return not reasons, reasons


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/tiny")
    p.add_argument("--data", default="data/tiny.txt")
    p.add_argument("--out", default="results/latest.json")
    p.add_argument("--baseline", help="results JSON of the model currently serving")
    args = p.parse_args()

    torch.manual_seed(0)
    model, tok, meta = load_checkpoint(args.ckpt)
    results = {"checkpoint": args.ckpt, "params": model.num_params()}
    results |= eval_val_loss(model, tok, args.data)
    results |= eval_smoke(model, tok)
    results |= eval_speed(model, tok)
    results |= eval_public_benchmarks(args.ckpt)

    baseline = json.loads(Path(args.baseline).read_text()) if args.baseline else None
    ok, reasons = decide(results, baseline)
    results["decision"] = "candidate" if ok else "reject"
    results["reasons"] = reasons

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=2))
    summary = {k: v for k, v in results.items() if k != "smoke_cases"}
    print(json.dumps(summary, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
