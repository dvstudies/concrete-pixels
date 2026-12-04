"""Render a Markdown review of generated counterfactual exam sets.

Each CSV row holds one image's set: {"image_path", "items":[...]}. For every item
it shows the type, question, the four options (gold marked) with the failure mode
each distractor is meant to catch, and the answer key per image.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

LETTERS = ["A", "B", "C", "D"]


def _pick_column(df: pd.DataFrame) -> str:
    if "counterfactual_json" in df.columns:
        return "counterfactual_json"
    for col in df.columns:
        if "counterfactual" in col.lower() or "items" in col.lower():
            return col
    raise SystemExit(f"No counterfactual column found in: {list(df.columns)}")


def _copy_image(image_path: str, assets_dir: Path, md_parent: Path) -> str | None:
    source = Path(str(image_path)).expanduser()
    if not source.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target.relative_to(md_parent).as_posix()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sets-csv", required=True)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    sets_csv = Path(args.sets_csv)
    output_md = Path(args.output_md)
    md_parent = output_md.parent
    assets_dir = md_parent / f"{output_md.stem}_assets"

    df = pd.read_csv(sets_csv)
    col = _pick_column(df)

    lines = [f"# Counterfactual Exam Review - {sets_csv.parent.name}", ""]
    image_count = 0
    item_count = 0

    for cell in df[col].tolist():
        try:
            data = json.loads(cell)
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(data, dict) or data.get("error"):
            continue
        items = data.get("items", [])
        if not items:
            continue
        image_count += 1
        name = data.get("image_name") or Path(str(data.get("image_path", ""))).name
        lines.append(f"## Image {image_count}: {name}")
        lines.append("")
        rel = _copy_image(data.get("image_path", ""), assets_dir, md_parent)
        if rel:
            lines.append(f"![{name}]({rel})")
            lines.append("")

        key = []
        for n, item in enumerate(items, start=1):
            item_count += 1
            gold = str(item.get("answer", "")).strip().upper()
            itype = str(item.get("type", ""))
            premise = item.get("premise_valid", True)
            premise_tag = " - PREMISE FALSE" if premise is False else ""
            lines.append(f"### Item {n} - `{itype}`{premise_tag}")
            lines.append("")
            lines.append(f"**Q:** {item.get('question', '')}")
            lines.append("")
            choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}
            fmodes = item.get("distractor_failure_modes", {}) if isinstance(item.get("distractor_failure_modes"), dict) else {}
            lines.append("| | Option | Gold | Distractor catches |")
            lines.append("|---|---|---|---|")
            for letter in LETTERS:
                text = str(choices.get(letter, "")).replace("|", "\\|")
                gold_mark = "**GOLD**" if letter == gold else ""
                fm = "" if letter == gold else str(fmodes.get(letter, "")).replace("|", "\\|")
                lines.append(f"| {letter} | {text} | {gold_mark} | {fm} |")
            lines.append("")
            rationale = str(item.get("rationale", "")).strip()
            if rationale:
                lines.append(f"*Rationale:* {rationale}")
                lines.append("")
            key.append(f"{n}:{gold}({itype})")
        lines.append(f"**Answer key:** {', '.join(key)}")
        lines.append("")
        lines.append("---")
        lines.append("")

    header = [f"- Images: {image_count} | Total items: {item_count}", ""]
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines[:2] + header + lines[2:]), encoding="utf-8")
    print(f"Wrote {image_count} images / {item_count} items to {output_md}")


if __name__ == "__main__":
    main()
