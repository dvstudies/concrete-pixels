import json
import re
from typing import Any


def dumps_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def error_cell(message: str, **extra: Any) -> str:
    payload = {"value": None, "error": message}
    payload.update(extra)
    return dumps_cell(payload)


def loads_object(value: str, where: str) -> dict:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{where}: expected JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{where}: expected JSON object, got {type(parsed).__name__}")
    return parsed


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    # drop chain-of-thought blocks when thinking is enabled (the JSON follows them)
    stripped = re.sub(r"<think>.*?</think>", "", stripped, flags=re.DOTALL).strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for offset in range(len(stripped)):
            if stripped[offset] != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(stripped, offset)
            except json.JSONDecodeError:
                continue
            break
        else:
            raise json.JSONDecodeError("no JSON object found", stripped, 0)
    if isinstance(parsed, list) and len(parsed) == 1 and isinstance(parsed[0], dict):
        parsed = parsed[0]
    if not isinstance(parsed, dict):
        raise ValueError("model output was JSON but not an object")
    return parsed


def safe_letter(value: Any) -> str:
    text = str(value or "").strip().upper()
    match = re.search(r"\b([ABCD])\b", text)
    if match:
        return match.group(1)
    for char in text:
        if char in {"A", "B", "C", "D"}:
            return char
    return ""
