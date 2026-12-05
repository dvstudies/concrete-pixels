"""Render the post-hoc item-judge verdicts: which generated items passed/failed.

Reads a CSV with cf_item + item_judge columns and reports per-item PASS/FAIL with
the judge's reason, plus per-type pass rates.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

LETTERS = ["A", "B", "C", "D"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judged-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--item-column", default="cf_item")
    parser.add_argument("--judge-column", default="item_judge")
    args = parser.parse_args()

    df = pd.read_csv(args.judged_csv)
    rows = []
    for _, row in df.iterrows():
        try:
            item = json.loads(row[args.item_column])
            judge = json.loads(row[args.judge_column])
        except (TypeError, KeyError, json.JSONDecodeError):
            continue
        rows.append((item, judge))

    by_type = defaultdict(lambda: [0, 0])  # type -> [passed, total]
    passed = failed = 0
    fail_lines = []
    for item, judge in rows:
        valid = bool(judge.get("valid")) and not judge.get("error")
        itype = str(item.get("type", ""))
        by_type[itype][1] += 1
        if valid:
            by_type[itype][0] += 1
            passed += 1
        else:
            failed += 1
            gold = str(item.get("answer", "")).upper()
            choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}
            fail_lines.append(
                f"### FAIL - `{itype}` - {item.get('image_name') or Path(str(item.get('image_path',''))).name}\n\n"
                f"**Q:** {item.get('question','')}\n\n"
                + "".join(
                    f"- {l}. {choices.get(l,'')}" + (" **(claimed gold)**" if l == gold else "") + "\n"
                    for l in LETTERS
                )
                + f"\n**Judge:** {judge.get('reason','') or judge.get('error','')}\n\n---\n"
            )

    total = passed + failed
    lines = [f"# Post-hoc Item Judge - {Path(args.judged_csv).parent.name}", ""]
    lines.append(f"- Items judged: {total} | **valid: {passed}** | invalid: {failed}")
    lines.append("")
    lines.append("## Pass rate by item type")
    lines.append("")
    lines.append("| Type | Valid / Total |")
    lines.append("|---|---|")
    for itype in sorted(by_type):
        p, t = by_type[itype]
        lines.append(f"| {itype} | {p}/{t} |")
    lines.append("")
    lines.append(f"## Rejected items ({failed})")
    lines.append("")
    lines.extend(fail_lines)

    Path(args.output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote judge report: {passed}/{total} valid -> {args.output_md}")


if __name__ == "__main__":
    main()
