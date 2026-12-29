# Coding standards

Short and enforced by CI where a tool can check it. Everything else is review.

## Python style

- **Python 3.12**, type hints on every public function. `mypy` checks `ownllm/`, `serve/` and `evals/`.
- **Formatting:** `ruff format` (Black-compatible, 110-character lines, double quotes). Never hand-format.
- **Linting:** `ruff check` with pyflakes, import order, bugbear, pyupgrade, simplify, naming,
  logging and bandit security rules. Config is in `pyproject.toml`.
- A `# noqa: <rule>` always says why on the same line.

```bash
pip install ruff mypy
ruff format . && ruff check . && mypy
```

## Layout

| Folder | Holds | Rule |
| --- | --- | --- |
| `ownllm/` | Library code: tokenizer, model, retrieval, generators | No web framework, no AWS calls at import time |
| `serve/` | FastAPI app | Thin: parse request, call `ownllm`, shape response |
| `evals/` | Eval gates | Exit code 0 = pass, 1 = fail; write a JSON result |
| `scripts/` | Command-line entry points | `argparse`, no hidden defaults that touch the cloud |
| `infra/` | CDK stack and its tests | Every security property has a synth test |
| `tests/` | Unit and API tests | No network, no AWS credentials |

## Patterns

- **Config from environment variables only**, read in one place (`serve/app.py`, `ownllm/generators.py`).
  Defaults must be safe and local (`LLM_PROVIDER=none`). No secrets in code, config files or images.
- **Swappable parts behind small interfaces:** a generator is `Callable[[str], str]`; the retriever has
  `search(query, k)`. New models or stores plug in without touching the API.
- **Fail closed:** if retrieval is weak, refuse; if a dependency is missing, `/health` returns 503
  instead of crash-looping; never guess an answer.
- **Errors:** raise specific exceptions in `ownllm/`; translate to `HTTPException` only in `serve/`.
  Don't swallow exceptions; log and re-raise or return a clear status.
- **Logging:** standard `logging`, lazy `%s` formatting, never f-strings in log calls.
  Anything a user typed goes through `redact_pii()` before it is logged. Never log retrieved
  document text, answers in full, tokens or keys.
- **Dependency injection for tests:** clients (Bedrock, S3) are parameters with a real default,
  so tests pass a fake (see `tests/test_generators.py`).
- **Determinism:** seeds on anything random; temperature 0 for evals.

## Tests

- Name tests after the behaviour: `test_refusal_never_calls_the_model`.
- Every bug fix adds a test that fails before the fix.
- New retrieval or prompt changes must keep `evals/run_rag_evals.py` passing.
- Client documents and real customer data never go into tests or fixtures; use `docs/sample/`.

## Git

- Branch from `main`: `feat/…`, `fix/…`, `docs/…`, `infra/…`.
- Commit messages in the imperative, first line under 72 characters
  (Conventional Commits style is welcome: `feat: add streaming to /v1/ask`).
- Changes reach `main` through a pull request with green CI; no direct pushes once the
  pilot has users.
- No secrets, client documents, `.env` files or checkpoints over a few MB in git.
