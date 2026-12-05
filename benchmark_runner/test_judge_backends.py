"""Unit tests for dual-backend (OpenAI API + Codex CLI) GPT-5.6 Sol judge."""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import judge_backends
import pedestrian_evaluate


def _sample_judge_json() -> str:
    section = {
        "route_grounding": {"score": 4, "analysis": "Correct route."},
        "pedestrian_verdict": {"score": 4, "analysis": "Correct verdict."},
        "traveller_calibration": {"score": 4, "analysis": "Unimpaired walker calibration."},
        "uncertainty_calibration": {"score": 3, "analysis": "Minor omission."},
        "error_control": {"score": 4, "analysis": "No hallucinations."},
        "major_error": False,
        "major_error_analysis": "",
    }
    return json.dumps({"reasoning": section, "answer": section})


def test_default_judge_is_gpt_56_sol_high():
    assert judge_backends.DEFAULT_JUDGE_MODEL == "gpt-5.6-sol"
    assert judge_backends.DEFAULT_REASONING_EFFORT == "high"
    assert pedestrian_evaluate.JUDGE_MODEL == "gpt-5.6-sol"
    assert pedestrian_evaluate.same_model_family("gpt-5.6-sol", "Qwen/Qwen3.5-122B-A10B-NVFP4") is False
    assert pedestrian_evaluate.same_model_family("Qwen/Qwen3.5-35B-A3B-FP8", "Qwen/Qwen3.5-122B-A10B-NVFP4") is True


def test_call_judge_api_sends_bearer_auth_reasoning_effort_and_schema(monkeypatch):
    captured = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=None):
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        body = json.dumps({
            "model": "gpt-5.6-sol",
            "choices": [{"message": {"content": _sample_judge_json()}}],
        }).encode("utf-8")
        return _FakeResp(body)

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setattr(judge_backends.urllib.request, "urlopen", _fake_urlopen)

    content, reported = judge_backends.call_judge(
        "api",
        "SYS",
        '{"question":"Q"}',
        model="gpt-5.6-sol",
        reasoning_effort="high",
        json_schema=pedestrian_evaluate.RESPONSE_SCHEMA,
    )
    assert reported == "gpt-5.6-sol"
    assert json.loads(content)["answer"]["pedestrian_verdict"]["score"] == 4
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer sk-test-123"
    assert captured["body"]["model"] == "gpt-5.6-sol"
    assert captured["body"]["reasoning_effort"] == "high"
    assert captured["body"]["max_completion_tokens"] == 4096
    assert captured["body"]["response_format"]["type"] == "json_schema"


def test_call_judge_api_requires_key_for_openai(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        judge_backends.call_judge_api("SYS", "USER", endpoint="https://api.openai.com/v1")


def test_call_judge_codex_invokes_codex_exec_with_schema_and_output_file(monkeypatch):
    captured = {}

    monkeypatch.setattr(judge_backends.shutil, "which", lambda name: "/usr/local/bin/codex")

    def _fake_run(cmd, input=None, text=None, capture_output=None, timeout=None, cwd=None):
        captured["cmd"] = cmd
        captured["input"] = input
        out_idx = cmd.index("--output-last-message") + 1
        Path(cmd[out_idx]).write_text(_sample_judge_json(), encoding="utf-8")
        schema_idx = cmd.index("--output-schema") + 1
        captured["schema"] = json.loads(Path(cmd[schema_idx]).read_text(encoding="utf-8"))
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(judge_backends.subprocess, "run", _fake_run)

    content, reported = judge_backends.call_judge(
        "codex",
        "SYS",
        '{"question":"Q"}',
        model="gpt-5.6-sol",
        reasoning_effort="high",
        json_schema=pedestrian_evaluate.RESPONSE_SCHEMA,
    )
    assert reported == "gpt-5.6-sol"
    assert json.loads(content)["reasoning"]["route_grounding"]["score"] == 4
    assert captured["cmd"][:6] == [
        "/usr/local/bin/codex",
        "exec",
        "--model",
        "gpt-5.6-sol",
        "--sandbox",
        "read-only",
    ]
    assert "--ephemeral" in captured["cmd"]
    assert '--skip-git-repo-check' in captured["cmd"]
    assert 'model_reasoning_effort="high"' in captured["cmd"]
    assert captured["cmd"][-1] == "-"
    assert "reasoning" in captured["schema"]["properties"]


def test_evaluate_one_both_backends(monkeypatch):
    item = {
        "rank": 1,
        "ids": ["P-001"],
        "probe_family": "clean_path",
        "question": "What affects an unimpaired walker?",
        "package": "Nothing materially affects an unimpaired walker.",
    }
    candidate = {
        "rank": 1,
        "reasoning": "Flat sidewalk, clear route.",
        "answer": "Nothing materially affects an unimpaired walker.",
    }

    calls = []

    def _fake_call_judge(backend, *args, **kwargs):
        calls.append((backend, kwargs["model"], kwargs["reasoning_effort"]))
        return _sample_judge_json(), kwargs["model"]

    monkeypatch.setattr(pedestrian_evaluate, "call_judge", _fake_call_judge)

    for backend in ("codex", "api"):
        rec = pedestrian_evaluate.evaluate_one(
            item,
            candidate,
            backend=backend,
            judge_model="gpt-5.6-sol",
            reasoning_effort="high",
        )
        assert rec["judge_model"] == "gpt-5.6-sol"
        assert rec["judge_backend"] == backend
        assert rec["judge_reasoning_effort"] == "high"
        assert rec["answer_major_error"] is False
        assert rec["reasoning_categories"]["route_grounding"]["score"] == 4

    assert calls == [
        ("codex", "gpt-5.6-sol", "high"),
        ("api", "gpt-5.6-sol", "high"),
    ]


def test_pedestrian_answers_resolve_image_path_handles_rank_prefix(tmp_path):
    import pedestrian_answers

    raw = tmp_path / "kv_1318585701_47.375370_8.546529_zurich-paradeplatz.jpg"
    raw.write_bytes(b"fakejpeg")
    resolved = pedestrian_answers.resolve_image_path(
        tmp_path, "001_kv_1318585701_47.375370_8.546529_zurich-paradeplatz.jpg"
    )
    assert resolved == raw

    exact = tmp_path / "001_kv_1318585701_47.375370_8.546529_zurich-paradeplatz.jpg"
    exact.write_bytes(b"exactjpeg")
    assert pedestrian_answers.resolve_image_path(tmp_path, exact.name) == exact
