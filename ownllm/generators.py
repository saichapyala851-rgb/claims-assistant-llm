"""Text generators the ask endpoint can use, chosen by LLM_PROVIDER.

- "none"    : no model; the answer quotes the best passage (default, free, always faithful)
- "bedrock" : a model on Amazon Bedrock through the Converse API (the pilot's choice)
- "openai"  : any OpenAI-compatible completions server, for example vLLM on your own GPU later

Every generator is just a callable prompt -> text, so swapping one for another
(or for your own trained model) is a config change, and the eval gate decides
which one serves.
"""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Callable

Generator = Callable[[str], str]

SYSTEM_PROMPT = (
    "You help service agents answer customers' questions about vehicle servicing, "
    "insurance claims and warranty claims. Answer only from the sources in the user "
    "message and cite them like [1]. If the sources don't answer the question, say "
    "you can't answer it. Never promise coverage or decide a claim."
)


def bedrock_generator(
    model_id: str, region: str | None = None, max_tokens: int = 400, client=None
) -> Generator:
    """Call a Bedrock model with the Converse API.

    The model must be enabled for the account in the Bedrock console first,
    and the task role needs bedrock:InvokeModel on it (the CDK stack grants it).
    `client` can be injected for tests.
    """
    if client is None:
        import boto3

        client = boto3.client("bedrock-runtime", region_name=region)

    def generate(prompt: str) -> str:
        response = client.converse(
            modelId=model_id,
            system=[{"text": SYSTEM_PROMPT}],
            messages=[{"role": "user", "content": [{"text": prompt}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": 0.0},
        )
        parts = response["output"]["message"]["content"]
        return "".join(p.get("text", "") for p in parts).strip()

    return generate


def openai_compatible_generator(endpoint: str, model: str = "", max_tokens: int = 400) -> Generator:
    def generate(prompt: str) -> str:
        body = json.dumps(
            {
                "model": model,
                "prompt": f"{SYSTEM_PROMPT}\n\n{prompt}",
                "max_tokens": max_tokens,
                "temperature": 0.0,
            }
        ).encode()
        req = urllib.request.Request(
            f"{endpoint.rstrip('/')}/v1/completions", data=body, headers={"content-type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read())["choices"][0]["text"].strip()

    return generate


def from_env() -> Generator | None:
    provider = os.environ.get("LLM_PROVIDER", "none").lower()
    if provider == "none":
        return None
    if provider == "bedrock":
        model_id = os.environ.get("BEDROCK_MODEL_ID")
        if not model_id:
            raise RuntimeError("LLM_PROVIDER=bedrock needs BEDROCK_MODEL_ID")
        return bedrock_generator(model_id, region=os.environ.get("AWS_REGION"))
    if provider == "openai":
        return openai_compatible_generator(os.environ["LLM_ENDPOINT"], os.environ.get("LLM_MODEL", ""))
    raise RuntimeError(f"unknown LLM_PROVIDER {provider!r}")
