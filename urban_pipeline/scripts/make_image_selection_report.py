"""Render a Markdown review of the image-interest curation gate.

Groups scored images into windows of batch_size and marks the top_k in each as
SELECTED. Shows every image's thumbnail, score, usability, feature count, and the
model's reason, so the curation decision is fully inspectable.
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd


def _copy_image(image_path: str, assets_dir: Path, md_parent: Path) -> str | None:
    source = Path(str(image_path)).expanduser()
    if not source.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target.relative_to(md_parent).as_posix()


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scored-csv", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--score-column", default="image_interest")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    scored_csv = Path(args.scored_csv)
    output_md = Path(args.output_md)
    md_parent = output_md.parent
    assets_dir = md_parent / f"{output_md.stem}_assets"

    df = pd.read_csv(scored_csv)
    records = []
    for value in df[args.score_column]:
        try:
            rec = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict) and not rec.get("error"):
            records.append(rec)

    lines = [f"# Image Curation Review - {scored_csv.parent.name}", ""]
    lines.append(f"- Keep top {args.top_k} of every {args.batch_size} | scored: {len(records)}")
    lines.append("")

    total_selected = 0
    for start in range(0, len(records), args.batch_size):
        window = records[start : start + args.batch_size]
        ranked = sorted(
            window,
            key=lambda r: (bool(r.get("usable", True)), _safe_float(r.get("score")), _safe_float(r.get("distinct_features"))),
            reverse=True,
        )
        keep = {id(r) for r in ranked[: args.top_k]}
        batch_no = start // args.batch_size + 1
        lines.append(f"## Batch {batch_no} (images {start + 1}-{start + len(window)})")
        lines.append("")
        for rec in ranked:
            selected = id(rec) in keep
            total_selected += 1 if selected else 0
            tag = "SELECTED" if selected else "dropped"
            name = rec.get("image_name") or Path(str(rec.get("image_path", ""))).name
            score = _safe_float(rec.get("score"))
            feats = rec.get("distinct_features", 0)
            usable = rec.get("usable", True)
            lines.append(f"### [{tag}] score {score:.0f} | features {feats} | usable {usable} - {name}")
            lines.append("")
            rel = _copy_image(rec.get("image_path", ""), assets_dir, md_parent)
            if rel:
                lines.append(f'<img src="{rel}" width="320">')
                lines.append("")
            lines.append(f"_{rec.get('reason', '')}_")
            lines.append("")
        lines.append("---")
        lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(records)} scored images ({total_selected} selected) to {output_md}")


if __name__ == "__main__":
    main()
