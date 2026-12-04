"""Render a Markdown report of the adversarial entropy filter.

Joins the per-adversary answer CSVs (text-only / option-only / low-res) by row
and marks each question PASS or FAIL: a question passes only if every adversary
is uncertain (entropy >= threshold), i.e. none can guess it without proper
visual access. Passed and not-passed questions are shown in separate sections.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

LETTERS = ["A", "B", "C", "D"]


def _load_answers(csv_path: Path) -> list[dict]:
    df = pd.read_csv(csv_path)
    out = []
    for _, row in df.iterrows():
        try:
            item = json.loads(row["question_item"])
            answer = json.loads(row["model_answer"])
        except (TypeError, KeyError, json.JSONDecodeError):
            item, answer = {}, {"error": "unparsable"}
        out.append({"item": item, "answer": answer})
    return out


def _copy_image(image_path: str, assets_dir: Path, md_parent: Path) -> str | None:
    source = Path(str(image_path)).expanduser()
    if not source.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target.relative_to(md_parent).as_posix()


def _fmt_probs(probs: dict) -> str:
    if not isinstance(probs, dict) or not probs:
        return "-"
    return ", ".join(f"{l}: {probs.get(l, 0.0) * 100:.0f}%" for l in LETTERS)


def _render_question(idx: int, item: dict, advs: dict, threshold: float,
                     criterion: str, assets_dir: Path, md_parent: Path) -> tuple[str, bool]:
    gold = str(item.get("answer", "")).strip().upper()
    choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}

    entropies = []
    errored = False
    correct_names = []
    confident = []
    for name, res in advs.items():
        ans = res["answer"]
        if ans.get("error") or ans.get("entropy") is None:
            errored = True
            continue
        ent = float(ans["entropy"])
        entropies.append(ent)
        if ans.get("correct"):
            correct_names.append(name)
        if ent < threshold:
            confident.append(name)
    min_entropy = min(entropies) if entropies else None
    all_uncertain = (not errored) and bool(entropies) and not confident
    all_wrong = (not errored) and not correct_names

    if criterion == "entropy":
        passed = all_uncertain
    elif criterion == "needs_image":
        passed = all_wrong
    else:  # both
        passed = all_wrong and all_uncertain

    picks = {name: str(res["answer"].get("prediction", "")).upper() for name, res in advs.items()}

    lines = []
    verdict = "PASS" if passed else "FAIL"
    lines.append(f"### Q{idx} - {item.get('aspect', '')} / {item.get('metric', '')} - {verdict}")
    lines.append("")
    rel = _copy_image(item.get("image_path", ""), assets_dir, md_parent)
    if rel:
        lines.append(f"![Q{idx} image]({rel})")
        lines.append("")
    lines.append(f"**Question:** {item.get('question', '')}")
    lines.append("")

    lines.append("| Option | Text | Gold | Picked by |")
    lines.append("|---|---|---|---|")
    for letter in LETTERS:
        text = str(choices.get(letter, "")).replace("|", "\\|")
        gold_mark = "gold" if letter == gold else ""
        pickers = ", ".join(name for name, p in picks.items() if p == letter)
        lines.append(f"| {letter} | {text} | {gold_mark} | {pickers} |")
    lines.append("")

    lines.append(f"| Adversary | Pred | Correct? | Entropy | Gold prob. | Probabilities |")
    lines.append("|---|---|---|---:|---:|---|")
    for name, res in advs.items():
        ans = res["answer"]
        if ans.get("error"):
            lines.append(f"| {name} | - | - | error | - | {ans.get('error', '')} |")
            continue
        ent = ans.get("entropy")
        ent_s = f"{ent:.3f}" if isinstance(ent, (int, float)) else "-"
        probs = ans.get("choice_probs", {})
        gold_prob = probs.get(gold, 0.0) if isinstance(probs, dict) else 0.0
        correct = "yes" if ans.get("correct") else "no"
        lines.append(
            f"| {name} | {ans.get('prediction', '')} | {correct} | {ent_s} | "
            f"{gold_prob * 100:.0f}% | {_fmt_probs(probs)} |"
        )
    lines.append("")
    min_s = f"{min_entropy:.3f}" if min_entropy is not None else "n/a"
    if passed:
        lines.append(
            f"**Verdict: PASS** - no adversary answered correctly and all were uncertain "
            f"(min entropy {min_s} >= {threshold})."
        )
    else:
        reasons = []
        if errored:
            reasons.append("an adversary errored")
        if criterion in ("needs_image", "both") and correct_names:
            reasons.append(f"answered correctly by: {', '.join(correct_names)}")
        if criterion in ("entropy", "both") and confident:
            reasons.append(f"confidently answered by: {', '.join(confident)} (entropy < {threshold})")
        lines.append(f"**Verdict: FAIL** - {'; '.join(reasons) or 'criterion not met'}.")
    lines.append("")
    lines.append("---")
    lines.append("")
    return "\n".join(lines), passed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--text-only", required=True)
    parser.add_argument("--option-only", required=True)
    parser.add_argument("--lowres", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--threshold", type=float, default=1.10)
    parser.add_argument(
        "--criterion", choices=["needs_image", "entropy", "both"], default="both",
        help="needs_image: no adversary correct; entropy: all uncertain; both: correct AND uncertain",
    )
    args = parser.parse_args()

    adv_csvs = {
        "text_only": _load_answers(Path(args.text_only)),
        "option_only": _load_answers(Path(args.option_only)),
        "lowres": _load_answers(Path(args.lowres)),
    }
    lengths = {name: len(rows) for name, rows in adv_csvs.items()}
    if len(set(lengths.values())) != 1:
        raise SystemExit(f"adversary CSVs differ in length: {lengths}")
    n = next(iter(lengths.values()))

    output_md = Path(args.output_md)
    md_parent = output_md.parent
    assets_dir = md_parent / f"{output_md.stem}_assets"

    passed_blocks, failed_blocks = [], []
    for i in range(n):
        item = adv_csvs["text_only"][i]["item"] or adv_csvs["option_only"][i]["item"]
        advs = {name: adv_csvs[name][i] for name in adv_csvs}
        block, passed = _render_question(
            i + 1, item, advs, args.threshold, args.criterion, assets_dir, md_parent
        )
        (passed_blocks if passed else failed_blocks).append(block)

    criterion_desc = {
        "needs_image": "no adversary answers correctly",
        "entropy": f"every adversary is uncertain (entropy >= {args.threshold})",
        "both": f"no adversary answers correctly AND every adversary is uncertain (entropy >= {args.threshold})",
    }[args.criterion]
    header = [
        f"# Adversarial Filter Review - {md_parent.name}",
        "",
        f"- Adversary answerer: Qwen3.5-35B (option-only / no-image / low-res x16)",
        f"- Pass criterion ({args.criterion}): {criterion_desc}",
        f"- Total: {n} | Passed: {len(passed_blocks)} | Failed: {len(failed_blocks)}",
        "",
        f"## PASSED ({len(passed_blocks)})",
        "",
    ]
    body = header + passed_blocks + [f"## NOT PASSED ({len(failed_blocks)})", ""] + failed_blocks
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(body), encoding="utf-8")
    print(f"Wrote {n} questions ({len(passed_blocks)} passed, {len(failed_blocks)} failed) to {output_md}")


if __name__ == "__main__":
    main()
