"""Text-only blind check for Codex-crafted items: ask the local model to answer
each item WITHOUT the photo. An item passes if the blind reader misses the gold.

Usage: blind_check_codex.py --dir outputs/codex_nav_blind
Writes <dir>/blind_check.json and prints a per-item verdict table.
"""

import argparse
import json
import re
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "nvidia/Qwen3.5-122B-A10B-NVFP4"

BLIND_PROMPT = """Answer this multiple-choice question. You cannot see the photo it refers to - use only the text. Reply with exactly one letter: A, B, C, or D.

{question}

A) {a}
B) {b}
C) {c}
D) {d}"""

DEC = json.JSONDecoder()


def last_json(text: str) -> dict | None:
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = DEC.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "question" in obj and "choices" in obj:
            best = obj
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/codex_nav_blind")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    d = Path(args.dir)

    results = []
    with httpx.Client(timeout=120) as client:
        for i in range(1, args.n + 1):
            f = d / f"q{i:02d}.out"
            item = last_json(f.read_text(errors="replace")) if f.exists() else None
            if not item:
                results.append({"i": i, "status": "parse_fail"})
                continue
            ch = item["choices"]
            prompt = BLIND_PROMPT.format(
                question=item["question"], a=ch.get("A", ""), b=ch.get("B", ""),
                c=ch.get("C", ""), d=ch.get("D", ""),
            )
            resp = client.post(API, json={
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 8,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            resp.raise_for_status()
            text = resp.json()["choices"][0]["message"]["content"]
            m = re.search(r"\b([ABCD])\b", text.upper())
            pick = m.group(1) if m else "?"
            gold = str(item.get("answer", "?")).upper()
            results.append({"i": i, "status": "ok", "blind_pick": pick, "gold": gold,
                            "leaks": pick == gold})
    (d / "blind_check.json").write_text(json.dumps(results, indent=1))
    ok = [r for r in results if r.get("status") == "ok"]
    leaks = sum(1 for r in ok if r["leaks"])
    for r in results:
        if r.get("status") != "ok":
            print(f"Q{r['i']:02d}: {r['status']}")
        else:
            verdict = "LEAKS (blind reader found gold)" if r["leaks"] else "blind-proof"
            print(f"Q{r['i']:02d}: gold={r['gold']} blind_pick={r['blind_pick']} -> {verdict}")
    print(f"\n{leaks}/{len(ok)} items leak to the text-only reader (chance would be ~{len(ok)*0.25:.1f})")


if __name__ == "__main__":
    main()
