"""Evaluate a Codex profile-questions round (navigation + normal/wheelchair/blind).

Per question: text-only blind check at 3 option rotations (content-following
leak vs position luck), option-length ratio, gold letter. Prints a verdict
table + aggregates; writes <dir>/eval.json for the optimization loop.
"""

import argparse
import json
import re
from pathlib import Path

import httpx

API = "http://127.0.0.1:8000/v1/chat/completions"
MODEL = "nvidia/Qwen3.5-122B-A10B-NVFP4"
L = ["A", "B", "C", "D"]
DEC = json.JSONDecoder()

BLIND = """Answer this multiple-choice question. You cannot see the photo it refers to - use only the text. Reply with exactly one letter: A, B, C, or D.

Route context: {nav}

{q}

A) {a}
B) {b}
C) {c}
D) {d}"""


def last_json(text: str) -> dict | None:
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = DEC.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "questions" in obj and "navigation" in obj:
            best = obj
    return best


def ask(client, nav, q, ch):
    prompt = BLIND.format(nav=nav, q=q, a=ch["A"], b=ch["B"], c=ch["C"], d=ch["D"])
    r = client.post(API, json={
        "model": MODEL, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": 8,
        "chat_template_kwargs": {"enable_thinking": False},
    })
    r.raise_for_status()
    m = re.search(r"\b([ABCD])\b", r.json()["choices"][0]["message"]["content"].upper())
    return m.group(1) if m else "?"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    d = Path(args.dir)

    rows = []
    with httpx.Client(timeout=180) as client:
        for i in range(1, args.n + 1):
            f = d / f"q{i:02d}.out"
            obj = last_json(f.read_text(errors="replace")) if f.exists() else None
            if not obj:
                rows.append({"img": i, "status": "parse_fail"})
                continue
            nav = str(obj.get("navigation", ""))
            for profile in ("normal", "wheelchair", "blind"):
                qq = obj["questions"].get(profile) or {}
                ch = qq.get("choices") or {}
                if set(ch) != set(L) or not qq.get("question"):
                    rows.append({"img": i, "profile": profile, "status": "malformed"})
                    continue
                gold = str(qq.get("answer", "?")).upper()
                lengths = [len(str(ch[k])) for k in L]
                ratio = max(lengths) / max(1, min(lengths))
                follows = 0
                for rot in (0, 1, 2):
                    rch = {L[k]: str(ch[L[(k + rot) % 4]]) for k in range(4)}
                    rgold = L[(L.index(gold) - rot) % 4] if gold in L else "?"
                    pick = ask(client, nav, qq["question"], rch)
                    follows += pick == rgold
                verdict = "TRUE_LEAK" if follows >= 2 else ("borderline" if follows == 1 else "blind_proof")
                rows.append({"img": i, "profile": profile, "status": "ok", "gold": gold,
                             "len_ratio": round(ratio, 2), "follows": follows, "verdict": verdict})

    (d / "eval.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if r.get("status") == "ok"]
    print(f"parsed images: {len({r['img'] for r in ok})}/{args.n} | questions evaluated: {len(ok)}")
    for profile in ("normal", "wheelchair", "blind"):
        p = [r for r in ok if r["profile"] == profile]
        leak = sum(r["verdict"] == "TRUE_LEAK" for r in p)
        bp = sum(r["verdict"] == "blind_proof" for r in p)
        print(f"  {profile:11s}: {len(p):2d} qs | TRUE_LEAK {leak} | borderline {len(p)-leak-bp} | blind_proof {bp}")
    golds = [r["gold"] for r in ok]
    print("gold spread:", {k: golds.count(k) for k in L})
    bad_ratio = sum(1 for r in ok if r["len_ratio"] > 1.5)
    print(f"length-ratio>1.5: {bad_ratio}/{len(ok)}")
    leaks = [r for r in ok if r["verdict"] == "TRUE_LEAK"]
    print(f"\nTOTAL TRUE LEAKS: {len(leaks)}/{len(ok)}")
    for r in leaks:
        print(f"  img{r['img']:02d} {r['profile']}")


if __name__ == "__main__":
    main()
