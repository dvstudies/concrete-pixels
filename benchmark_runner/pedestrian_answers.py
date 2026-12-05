#!/usr/bin/env python3
"""Run the pedestrian control set through a local vLLM OpenAI-compatible server.

Self-contained: reads pedestrian_items.json and ./images, writes JSONL + manifest.
Resumable - already-completed ranks are skipped, so a killed run can be restarted.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import mimetypes
import os
import re
import time
import urllib.request
from pathlib import Path


HERE = Path(__file__).resolve().parent
ITEMS = HERE / "pedestrian_items.json"
DEFAULT_IMAGES_CANDIDATES = (
    HERE / "images",
    HERE.parent / "dataset" / "images_zurich",
    HERE.parent.parent / "city_project_framework_based" / "data" / "images_zurich",
)
EXPECTED = 77


def resolve_images_dir(cli_value: Path | None) -> Path:
    if cli_value is not None:
        return cli_value.expanduser().resolve()
    env_value = os.environ.get("CONCRETEPIXELS_IMAGES_DIR")
    if env_value:
        return Path(env_value).expanduser().resolve()
    for candidate in DEFAULT_IMAGES_CANDIDATES:
        if candidate.is_dir():
            return candidate
    return DEFAULT_IMAGES_CANDIDATES[0]

SYSTEM_PROMPT = """You are answering one item in a held-out visual urban-accessibility benchmark.
Inspect the image and answer only the user's question. Treat the traveller as a pedestrian on foot with no
mobility, visual, or other impairment: an ordinary adult walker. Ground every claim in visible evidence on
the stated route. This traveller can step over curbs, walk on cobbles, gravel, grass and uneven paving, use
stairs, cross at any point the scene allows, and step around obstructions. Features that would obstruct a
wheelchair user or a blind traveller - curb lips, surface roughness, narrow gaps, missing tactile cues, the
absence of a ramp - are normally irrelevant to this traveller, and must not be reported as barriers unless
the image shows they genuinely impede an unimpaired walker. What can genuinely matter is traffic and
crossings, signals, crowding, physical obstruction of the whole path, sustained gradient or long stairs,
distance, and footing on wet, loose, grooved, or stepped surfaces. If the honest answer is that nothing on
the route materially affects this traveller, say so plainly; that is a valid and expected answer. Do not
assume signal phases, moving traffic, exact dimensions, legal compliance, assistance, conditions outside the
frame, or hidden route continuation. If decisive geometry is occluded or ambiguous, state that uncertainty.
Do not discuss the benchmark, rubric, reference answer, reviewer feedback, or how the question was written.
Keep internal analysis concise (at most 300 words), then always provide a direct final answer in 1-3 sentences."""


def resolve_image_path(images_dir: Path, filename: str) -> Path:
    """Resolve a benchmark image filename against staged (NNN_kv_...) or raw (kv_...) layouts."""
    exact = images_dir / filename
    if exact.is_file():
        return exact
    stripped = re.sub(r"^\d+_", "", filename)
    fallback = images_dir / stripped
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"Image {filename!r} not found in {images_dir} (also checked {stripped!r}). "
        "Stage images via `python3 dataset/fetch_and_stage_images.py` or pass --images-dir."
    )


def data_uri(path: Path) -> str:
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


def existing(output: Path) -> dict[int, dict]:
    if not output.exists():
        return {}
    return {
        int(item["rank"]): item
        for line in output.read_text().splitlines() if line.strip()
        for item in [json.loads(line)]
    }


def request_json(payload: dict, endpoint: str, timeout: int) -> dict:
    request = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def run_one(
    item: dict, endpoint: str, timeout: int, model: str, images_dir: Path
) -> dict:
    image = resolve_image_path(images_dir, item["image"])
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_uri(image)}},
                {"type": "text", "text": item["question"]},
            ]},
        ],
        "temperature": 0.6,
        "top_p": 0.95,
        "seed": 42,
        "max_tokens": 4096,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    error = None
    for attempt in range(1, 4):
        payload["seed"] = 41 + attempt
        started = time.time()
        try:
            api = request_json(payload, endpoint, timeout)
            message = api["choices"][0]["message"]
            answer = (message.get("content") or "").strip()
            reasoning = (message.get("reasoning")
                         or message.get("reasoning_content") or "").strip()
            if not reasoning:
                raise ValueError("Thinking enabled but reasoning content was empty")
            answer_mode = "same thinking completion"
            if not answer:
                # Thinking consumed the budget. Preserve it and ask the same model
                # for a bounded final answer with thinking off.
                final = request_json({
                    **payload,
                    "messages": [*payload["messages"], {
                        "role": "assistant",
                        "content": ("Internal analysis already completed. Now provide only "
                                    "the direct final answer in 1-3 sentences."),
                    }],
                    "max_tokens": 300,
                    "chat_template_kwargs": {"enable_thinking": False},
                }, endpoint, timeout)
                answer = (final["choices"][0]["message"].get("content") or "").strip()
                if not answer:
                    raise ValueError("Model returned an empty fallback answer")
                answer_mode = "bounded final-answer continuation after thinking"
            return {
                "rank": item["rank"],
                "ids": item["ids"],
                "image": item["image"],
                "question": item["question"],
                "probe_family": item["probe_family"],
                "reasoning": reasoning,
                "answer": answer,
                "answer_mode": answer_mode,
                "model": api.get("model", model),
                "seed": payload["seed"],
                "usage": api.get("usage", {}),
                "latency_seconds": round(time.time() - started, 3),
            }
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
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
        "--endpoint",
        default=os.environ.get("VLLM_ENDPOINT", "http://127.0.0.1:8000/v1"),
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Directory containing the Zurich street images (or set CONCRETEPIXELS_IMAGES_DIR).",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    images_dir = resolve_images_dir(args.images_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found: {images_dir}. "
            "Pass --images-dir or set CONCRETEPIXELS_IMAGES_DIR to the Zurich street images folder."
        )

    items = json.loads(ITEMS.read_text())
    if len(items) != EXPECTED:
        raise ValueError(f"Expected {EXPECTED} items, found {len(items)}")
    records = existing(args.output)
    pending = [i for i in items if i["rank"] not in records]
    print(f"{len(records)} existing; submitting {len(pending)} items to {args.model}",
          flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(run_one, i, args.endpoint, args.timeout, args.model, images_dir): i
            for i in pending
        }
        for future in concurrent.futures.as_completed(futures):
            record = future.result()
            records[record["rank"]] = record
            write(records, args.output)
            print(f"rank {record['rank']:03d}: {record['latency_seconds']:.1f}s "
                  f"({len(records)}/{EXPECTED} saved)", flush=True)

    completed = list(records.values())
    args.manifest.write_text(json.dumps({
        "model": args.model,
        "official_huggingface_repo": f"https://huggingface.co/{args.model}",
        "category": "Pedestrian",
        "source": "Pedestrian benchmark - organized.csv",
        "unit_of_evaluation": (
            "one record per rank (77 unique images/journeys); the 122 table rows include "
            "duplicate ranks inherited from the wheelchair feedback structure, and those "
            "rows share a record"
        ),
        "question_field": (
            "pedestrian control question; no evaluation package, rubric, or reference "
            "answer sent to the candidate"
        ),
        "records_completed": len(records),
        "expected_records": EXPECTED,
        "empty_answers": sum(1 for r in completed if not r["answer"].strip()),
        "empty_reasoning": sum(1 for r in completed if not r["reasoning"].strip()),
        "answer_mode_counts": {
            mode: sum(1 for r in completed if r["answer_mode"] == mode)
            for mode in {r["answer_mode"] for r in completed}
        },
        "generation": {
            "temperature": 0.6, "top_p": 0.95, "seed": 42, "max_tokens": 4096,
            "enable_thinking": True, "reasoning_parser": "qwen3",
            "answer_fallback": (
                "If thinking consumes the completion budget, preserve its reasoning and "
                "request a <=300-token final answer from the same model with thinking disabled."
            ),
        },
        "system_prompt": SYSTEM_PROMPT,
        "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
    }, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records to {args.output}", flush=True)


if __name__ == "__main__":
    main()
