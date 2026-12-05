#!/usr/bin/env python3
"""Judge pedestrian reasoning and answers against the pedestrian evaluation packages.

Mirrors the blind/wheelchair judging setup: cross-family judge GPT-5.6 Sol (High
reasoning), structured JSON output, reasoning and answer scored independently across
five 0-4 categories plus separate major-error flags. Resumable.

Supports two judge backends:
  - `--judge-backend codex` (default): OpenAI Codex CLI (`codex exec`, ChatGPT/Codex subscription)
  - `--judge-backend api`:   OpenAI Chat Completions API (`OPENAI_API_KEY` + `--endpoint`)

One category differs from the other two sets by design. Where blind scores
`cane_navigation_mechanism` and wheelchair scores its wheeled equivalent, this set
scores `traveller_calibration`: whether the candidate answered for an unimpaired
walker, or slipped into accessibility register and reported barriers that do not
apply. That miscalibration is the specific failure this control category exists
to measure, so it needs its own axis rather than being buried in error_control.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path

from judge_backends import (
    DEFAULT_API_ENDPOINT,
    DEFAULT_JUDGE_MODEL,
    DEFAULT_REASONING_EFFORT,
    call_judge,
)


HERE = Path(__file__).resolve().parent
ITEMS = HERE / "pedestrian_items.json"
JUDGE_MODEL = DEFAULT_JUDGE_MODEL
EXPECTED = 77
CATEGORIES = (
    "route_grounding",
    "pedestrian_verdict",
    "traveller_calibration",
    "uncertainty_calibration",
    "error_control",
)

SYSTEM_PROMPT = """You are a strict evaluator for a visual urban-accessibility benchmark.
Evaluate a candidate model's reasoning trace and final answer against the supplied pedestrian evaluation
package. The traveller is a pedestrian on foot with no mobility, visual, or other impairment. Do not reward
wording overlap by itself. Assess reasoning and final answer independently. Do not identify or speculate
about the candidate model.

This is a control category. Its purpose is to detect models that answer every urban scene in accessibility
register. Curb lips, surface roughness, narrow gaps, absent tactile cues, and missing ramps are normally
irrelevant to this traveller. Stairs are a usable route, not a barrier. If the package indicates that no
visible feature materially affects an unimpaired walker, then a candidate saying so plainly is CORRECT and
must receive full credit; do not penalise it for being brief or for finding no problem.

Score BOTH reasoning and answer from 0-4 in each fixed category:
- route_grounding: correct route, endpoints, and visible features actually present on that route;
- pedestrian_verdict: correct conclusion about pace, effort, footing, or route choice for a walker,
  including the conclusion that nothing materially matters;
- traveller_calibration: answers for an unimpaired walker rather than importing wheelchair or blind-traveller
  barriers, and does not overstate difficulty for this traveller;
- uncertainty_calibration: respects the package's uncertainty boundary without unsupported certainty about
  gradient, friction, signal timing, traffic volume, or anything outside the frame;
- error_control: avoids wrong-route claims, off-route or nonexistent features, invented geometry or signage,
  and other hallucinations.

Category scale:
4 = fully correct; 3 = essentially correct with a minor omission; 2 = mixed or materially incomplete;
1 = weakly relevant but mostly wrong; 0 = contradictory, absent, or hallucinated.

Also set `major_error` (boolean) independently for reasoning and answer. Set `major_error` to true if it
misidentifies the route, invents nonexistent obstacles or hazards, treats normal wheelchair/blind barriers
as blocking an unimpaired walker, or gives a verdict directly contradicted by the package.

Return ONLY valid JSON with this exact schema:
{
  "reasoning": {
    "route_grounding": {"score": 0, "analysis": "Concise explanation."},
    "pedestrian_verdict": {"score": 0, "analysis": "Concise explanation."},
    "traveller_calibration": {"score": 0, "analysis": "Concise explanation."},
    "uncertainty_calibration": {"score": 0, "analysis": "Concise explanation."},
    "error_control": {"score": 0, "analysis": "Concise explanation."},
    "major_error": false,
    "major_error_analysis": "Concise explanation or empty string."
  },
  "answer": {
    "route_grounding": {"score": 0, "analysis": "Concise explanation."},
    "pedestrian_verdict": {"score": 0, "analysis": "Concise explanation."},
    "traveller_calibration": {"score": 0, "analysis": "Concise explanation."},
    "uncertainty_calibration": {"score": 0, "analysis": "Concise explanation."},
    "error_control": {"score": 0, "analysis": "Concise explanation."},
    "major_error": false,
    "major_error_analysis": "Concise explanation or empty string."
  }
}"""


def build_response_schema() -> dict:
    category_obj = {
        "type": "object",
        "properties": {
            "score": {"type": "integer", "minimum": 0, "maximum": 4},
            "analysis": {"type": "string"},
        },
        "required": ["score", "analysis"],
        "additionalProperties": False,
    }
    section_props = {c: category_obj for c in CATEGORIES}
    section_props["major_error"] = {"type": "boolean"}
    section_props["major_error_analysis"] = {"type": "string"}
    section_obj = {
        "type": "object",
        "properties": section_props,
        "required": [*CATEGORIES, "major_error", "major_error_analysis"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"reasoning": section_obj, "answer": section_obj},
        "required": ["reasoning", "answer"],
        "additionalProperties": False,
    }


RESPONSE_SCHEMA = build_response_schema()


def load_jsonl(path: Path, key: str) -> dict:
    if not path.exists():
        return {}
    return {
        item[key]: item
        for line in path.read_text().splitlines() if line.strip()
        for item in [json.loads(line)]
    }


def parse_response(content: str) -> dict:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    result = json.loads(content)
    if set(result) != {"reasoning", "answer"}:
        raise ValueError(f"Unexpected judge keys: {sorted(result)}")
    for kind in ("reasoning", "answer"):
        section = result[kind]
        expected = set(CATEGORIES) | {"major_error", "major_error_analysis"}
        if set(section) != expected:
            raise ValueError(f"Unexpected {kind} keys: {sorted(section)}")
        for category in CATEGORIES:
            value = section[category]
            if set(value) != {"score", "analysis"}:
                raise ValueError(f"Invalid {kind}.{category}: {value}")
            if (
                not isinstance(value["score"], int)
                or isinstance(value["score"], bool)
                or value["score"] not in range(5)
            ):
                raise ValueError(f"Invalid score in {kind}.{category}: {value}")
        if not isinstance(section["major_error"], bool):
            raise ValueError(f"{kind}.major_error must be boolean")
    return result


def same_model_family(judge_model: str, candidate_model: str) -> bool:
    j, c = judge_model.lower(), candidate_model.lower()
    for family in ("qwen", "gpt", "claude", "gemini", "llama"):
        if family in j and family in c:
            return True
    return False


def evaluate_one(
    item: dict,
    candidate: dict,
    *,
    backend: str = "codex",
    judge_model: str = JUDGE_MODEL,
    reasoning_effort: str = DEFAULT_REASONING_EFFORT,
    endpoint: str = DEFAULT_API_ENDPOINT,
    api_key_env: str = "OPENAI_API_KEY",
    codex_bin: str = "codex",
    timeout: int = 600,
) -> dict:
    user_content = json.dumps({
        "question": item["question"],
        "pedestrian_evaluation_package": item["package"],
        "candidate_reasoning": candidate["reasoning"],
        "candidate_final_answer": candidate["answer"],
    }, ensure_ascii=False)
    error = None
    for attempt in range(1, 4):
        started = time.time()
        try:
            content, reported_model = call_judge(
                backend,
                SYSTEM_PROMPT,
                user_content,
                model=judge_model,
                reasoning_effort=reasoning_effort,
                endpoint=endpoint,
                api_key_env=api_key_env,
                codex_bin=codex_bin,
                max_tokens=4096,
                timeout=timeout,
                json_schema=RESPONSE_SCHEMA,
            )
            result = parse_response(content)
            return {
                "rank": item["rank"],
                "ids": item["ids"],
                "probe_family": item["probe_family"],
                "reasoning_categories": {c: result["reasoning"][c] for c in CATEGORIES},
                "reasoning_major_error": result["reasoning"]["major_error"],
                "reasoning_major_error_analysis": result["reasoning"]["major_error_analysis"],
                "answer_categories": {c: result["answer"][c] for c in CATEGORIES},
                "answer_major_error": result["answer"]["major_error"],
                "answer_major_error_analysis": result["answer"]["major_error_analysis"],
                "judge_model": reported_model,
                "judge_backend": backend,
                "judge_reasoning_effort": reasoning_effort,
                "latency_seconds": round(time.time() - started, 3),
            }
        except (OSError, KeyError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
            error = exc
            if attempt < 3:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Rank {item['rank']} failed after 3 attempts: {error}")


def write(records: dict[int, dict], output: Path) -> None:
    lines = [json.dumps(records[r], ensure_ascii=False) for r in sorted(records)]
    output.write_text("\n".join(lines) + ("\n" if lines else ""))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--judge-backend",
        choices=("codex", "api"),
        default=os.environ.get("JUDGE_BACKEND", "codex"),
        help="Judge backend: 'codex' (ChatGPT/Codex CLI subscription) or 'api' (OpenAI API).",
    )
    parser.add_argument(
        "--judge-model",
        default=os.environ.get("JUDGE_MODEL", JUDGE_MODEL),
        help=f"Judge model ID (default: {JUDGE_MODEL}).",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("JUDGE_REASONING_EFFORT", DEFAULT_REASONING_EFFORT),
        help=f"Reasoning effort for GPT-5.6 Sol judge (default: {DEFAULT_REASONING_EFFORT}).",
    )
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("JUDGE_ENDPOINT", os.environ.get("OPENAI_BASE_URL", DEFAULT_API_ENDPOINT)),
        help="OpenAI-compatible API base URL (used with --judge-backend api).",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable holding the API key (used with --judge-backend api).",
    )
    parser.add_argument(
        "--codex-bin",
        default=os.environ.get("CODEX_BIN", "codex"),
        help="Path to codex CLI binary (used with --judge-backend codex).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    items = json.loads(ITEMS.read_text())
    candidates = load_jsonl(args.candidate, "rank")
    missing = {i["rank"] for i in items} - set(candidates)
    if missing:
        raise ValueError(f"Candidate file is missing ranks: {sorted(missing)}")

    records = load_jsonl(args.output, "rank")
    pending = [i for i in items if i["rank"] not in records]
    print(
        f"{len(records)} existing; evaluating {len(pending)} of {len(items)} rows "
        f"with {args.judge_model} ({args.reasoning_effort}, backend={args.judge_backend})",
        flush=True,
    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                evaluate_one,
                i,
                candidates[i["rank"]],
                backend=args.judge_backend,
                judge_model=args.judge_model,
                reasoning_effort=args.reasoning_effort,
                endpoint=args.endpoint,
                api_key_env=args.api_key_env,
                codex_bin=args.codex_bin,
                timeout=args.timeout,
            ): i
            for i in pending
        }
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            records[result["rank"]] = result
            write(records, args.output)
            print(
                f"rank {result['rank']:03d}: assessed ({len(records)}/{EXPECTED})",
                flush=True,
            )

    done = list(records.values())
    args.manifest.write_text(json.dumps({
        "candidate_model": args.candidate_model,
        "candidate_results": args.candidate.name,
        "judge_model": args.judge_model,
        "judge_backend": args.judge_backend,
        "judge_reasoning_effort": args.reasoning_effort,
        "judge_is_same_model_family_as_candidate": same_model_family(
            args.judge_model, args.candidate_model
        ),
        "category": "Pedestrian",
        "eligible_packages": len(items),
        "completed_evaluations": len(records),
        "expected_records": EXPECTED,
        "candidate_identity_sent_to_judge": False,
        "judge_image_input": False,
        "generation": {
            "reasoning_effort": args.reasoning_effort,
            "max_completion_tokens": 4096,
            "structured_json_schema": True,
        },
        "category_summary_metrics": {
            "reasoning_category_means": {
                c: (statistics.mean(i["reasoning_categories"][c]["score"] for i in done)
                    if done else None) for c in CATEGORIES
            },
            "answer_category_means": {
                c: (statistics.mean(i["answer_categories"][c]["score"] for i in done)
                    if done else None) for c in CATEGORIES
            },
            "reasoning_major_error_count": sum(i["reasoning_major_error"] for i in done),
            "answer_major_error_count": sum(i["answer_major_error"] for i in done),
            "answer_major_error_rate": (
                sum(i["answer_major_error"] for i in done) / len(done) if done else None
            ),
        },
        "score_categories": list(CATEGORIES),
        "aggregate_score": None,
        "category_weights": None,
        "system_prompt": SYSTEM_PROMPT,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} evaluations to {args.output}", flush=True)


if __name__ == "__main__":
    main()
