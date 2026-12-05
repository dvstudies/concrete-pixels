"""Render a Markdown review report from a questions CSV.

Each row's question JSON is parsed and shown with the image, the four
choices (gold answer marked), the private cue, and the rationale. Images are
copied next to the Markdown file so the report renders in VS Code over SSH.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

LETTERS = ["A", "B", "C", "D"]


def _parse_cell(cell: object) -> list[dict]:
    """Return the question dicts in a cell.

    Handles both one-question-per-cell (cue pipeline) and a cell holding a
    ``{"questions": [...]}`` list (direct-from-image pipeline).
    """
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        obj = json.loads(cell)
    except json.JSONDecodeError:
        return []
    if not isinstance(obj, dict) or obj.get("error"):
        return []
    if isinstance(obj.get("questions"), list):
        out = []
        for q in obj["questions"]:
            if isinstance(q, dict) and "question" in q and "choices" in q:
                q.setdefault("image_path", obj.get("image_path", ""))
                out.append(q)
        return out
    if "question" in obj and "choices" in obj:
        return [obj]
    return []


def _pick_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    for col in df.columns:
        if "question" in col.lower():
            return col
    raise SystemExit(f"No question column found in CSV columns: {list(df.columns)}")


def _copy_image(image_path: str, assets_dir: Path, md_parent: Path) -> str | None:
    source = Path(str(image_path)).expanduser()
    if not source.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target.relative_to(md_parent).as_posix()


def render(questions_csv: Path, output_md: Path, limit: int) -> int:
    df = pd.read_csv(questions_csv)
    col = _pick_column(df, "question_json")

    items: list[dict] = []
    for cell in df[col].tolist():
        for parsed in _parse_cell(cell):
            items.append(parsed)
            if len(items) >= limit:
                break
        if len(items) >= limit:
            break

    md_parent = output_md.parent
    assets_dir = md_parent / f"{output_md.stem}_assets"

    lines: list[str] = []
    lines.append(f"# Question Review - {questions_csv.parent.name}")
    lines.append("")
    lines.append(f"- Source CSV: `{questions_csv}`")
    lines.append(f"- Questions shown: {len(items)}")
    lines.append("")
    lines.append("## Questions")
    lines.append("")

    for idx, item in enumerate(items, start=1):
        aspect = str(item.get("aspect", "")).strip()
        metric = str(item.get("metric", "")).strip()
        header_bits = " / ".join(b for b in (aspect, metric) if b)
        lines.append(f"### Q{idx}" + (f" - {header_bits}" if header_bits else ""))
        lines.append("")

        rel = _copy_image(item.get("image_path", ""), assets_dir, md_parent)
        if rel:
            lines.append(f"![Q{idx} image]({rel})")
            lines.append("")

        lines.append(f"**Question:** {item.get('question', '')}")
        lines.append("")

        gold = str(item.get("answer", "")).strip().upper()
        choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}
        lines.append("| Option | Text | |")
        lines.append("|---|---|---|")
        for letter in LETTERS:
            marker = "**gold**" if letter == gold else ""
            text = str(choices.get(letter, "")).replace("|", "\\|")
            lines.append(f"| {letter} | {text} | {marker} |")
        lines.append("")
        lines.append(f"**Gold answer:** {gold}")
        lines.append("")

        cue = str(item.get("cue", "")).strip()
        if cue:
            lines.append(f"**Cue (private evidence):** {cue}")
            lines.append("")
        rationale = str(item.get("rationale", "")).strip()
        if rationale:
            lines.append(f"**Rationale:** {rationale}")
            lines.append("")
        lines.append("---")
        lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return len(items)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()
    count = render(Path(args.questions_csv), Path(args.output_md), args.limit)
    print(f"Wrote {count} questions to {args.output_md}")


if __name__ == "__main__":
    main()
