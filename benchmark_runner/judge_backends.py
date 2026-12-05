#!/usr/bin/env python3
"""Dual-backend LLM judge client: OpenAI-compatible HTTP API and Codex CLI subscription.

Supports both:
  1. `api`   - OpenAI Chat Completions API (https://api.openai.com/v1 or custom OPENAI_BASE_URL)
               authenticated via OPENAI_API_KEY (or a custom env var).
  2. `codex` - OpenAI Codex CLI (`codex exec`) authenticated via a ChatGPT/Codex subscription
               (`codex login`), writing the structured JSON response via `--output-schema` and `-o`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_JUDGE_MODEL = "gpt-5.6-sol"
DEFAULT_REASONING_EFFORT = "high"
DEFAULT_API_ENDPOINT = "https://api.openai.com/v1"


def _is_reasoning_openai_model(model: str) -> bool:
    m = model.lower()
    return m.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def call_judge_api(
    system_prompt: str,
    user_content: str,
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    endpoint: str = DEFAULT_API_ENDPOINT,
    api_key: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    max_tokens: int = 4096,
    timeout: int = 600,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Call an OpenAI or OpenAI-compatible Chat Completions endpoint."""
    key = api_key if api_key is not None else os.environ.get(api_key_env, "").strip()
    if not key and "api.openai.com" in endpoint:
        raise RuntimeError(
            f"Missing API key in environment variable {api_key_env} for endpoint {endpoint}. "
            "Export OPENAI_API_KEY or switch to --judge-backend codex."
        )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
    }

    if json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "judge_evaluation",
                "strict": True,
                "schema": json_schema,
            },
        }
    else:
        payload["response_format"] = {"type": "json_object"}

    if _is_reasoning_openai_model(model):
        payload["max_completion_tokens"] = max_tokens
        if reasoning_effort and reasoning_effort.lower() != "none":
            payload["reasoning_effort"] = reasoning_effort
    else:
        payload["max_tokens"] = max_tokens
        payload["temperature"] = 0
        payload["top_p"] = 1
        payload["seed"] = 42

    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"

    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.load(response)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Judge API HTTP {exc.code}: {body}") from exc

    content = (raw["choices"][0]["message"].get("content") or "").strip()
    if not content:
        raise ValueError("Judge API returned empty message content")
    return content, str(raw.get("model", model))


def call_judge_codex(
    system_prompt: str,
    user_content: str,
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    codex_bin: str = "codex",
    timeout: int = 600,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Call OpenAI Codex CLI (`codex exec`) using a ChatGPT/Codex subscription."""
    resolved_bin = shutil.which(codex_bin) or (codex_bin if Path(codex_bin).is_file() else None)
    if not resolved_bin:
        raise RuntimeError(
            f"Codex CLI executable not found: {codex_bin!r}. "
            "Install Codex CLI (`codex login`) or use --judge-backend api with OPENAI_API_KEY."
        )

    prompt = (
        f"{system_prompt}\n\n"
        "Respond ONLY with a valid JSON object matching the required schema. "
        "Do not run shell commands or inspect files.\n\n"
        f"INPUT JSON:\n{user_content}\n"
    )

    with tempfile.TemporaryDirectory(prefix="concretepixels_codex_") as tmpdir:
        tmp = Path(tmpdir)
        out_path = tmp / "last_message.json"
        cmd = [
            resolved_bin,
            "exec",
            "--model",
            model,
            "--sandbox",
            "read-only",
            "--skip-git-repo-check",
            "--ephemeral",
            "--output-last-message",
            str(out_path),
        ]
        if reasoning_effort and reasoning_effort.lower() != "none":
            cmd.extend(["-c", f'model_reasoning_effort="{reasoning_effort}"'])
        if json_schema is not None:
            schema_path = tmp / "schema.json"
            schema_path.write_text(json.dumps(json_schema, indent=2), encoding="utf-8")
            cmd.extend(["--output-schema", str(schema_path)])
        cmd.append("-")

        proc = subprocess.run(
            cmd,
            input=prompt,
            text=True,
            capture_output=True,
            timeout=timeout,
            cwd=tmpdir,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()[-500:]
            raise RuntimeError(f"codex exec exited with code {proc.returncode}: {err}")

        if out_path.is_file():
            content = out_path.read_text(encoding="utf-8").strip()
        else:
            content = (proc.stdout or "").strip()

    if not content:
        raise ValueError("codex exec returned empty output")
    return content, model


def call_judge(
    backend: str,
    system_prompt: str,
    user_content: str,
    *,
    model: str = DEFAULT_JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    endpoint: str = DEFAULT_API_ENDPOINT,
    api_key: str | None = None,
    api_key_env: str = "OPENAI_API_KEY",
    codex_bin: str = "codex",
    max_tokens: int = 4096,
    timeout: int = 600,
    json_schema: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """Dispatch a judge call to either `api` or `codex`."""
    if backend == "api":
        return call_judge_api(
            system_prompt,
            user_content,
            model=model,
            reasoning_effort=reasoning_effort,
            endpoint=endpoint,
            api_key=api_key,
            api_key_env=api_key_env,
            max_tokens=max_tokens,
            timeout=timeout,
            json_schema=json_schema,
        )
    if backend == "codex":
        return call_judge_codex(
            system_prompt,
            user_content,
            model=model,
            reasoning_effort=reasoning_effort,
            codex_bin=codex_bin,
            timeout=timeout,
            json_schema=json_schema,
        )
    raise ValueError(f"Unsupported judge backend: {backend!r} (expected 'api' or 'codex')")
