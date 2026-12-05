"""Render a Markdown report of the v3 graph-grounded Track B output.

Per image: the photo, its verified barrier graph (barriers + blocked groups,
absent features, occluded regions), and every derived item (question, options
with gold marked, type, causal_depth, and source_fact_ids for provenance).
"""

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

LETTERS = ["A", "B", "C", "D"]


def _copy_image(image_path: str, assets_dir: Path, md_parent: Path) -> str | None:
    source = Path(str(image_path)).expanduser()
    if not source.is_file():
        return None
    assets_dir.mkdir(parents=True, exist_ok=True)
    target = assets_dir / source.name
    if not target.exists():
        shutil.copy2(source, target)
    return target.relative_to(md_parent).as_posix()


def _load_items(items_csv: Path) -> list[dict]:
    df = pd.read_csv(items_csv)
    col = "item_json" if "item_json" in df.columns else df.columns[-1]
    items = []
    for value in df[col]:
        try:
            obj = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(obj, dict) and not obj.get("error") and obj.get("question"):
            items.append(obj)
    return items


def _load_graphs(graphs_csv: Path | None) -> dict[str, dict]:
    if not graphs_csv or not graphs_csv.exists():
        return {}
    df = pd.read_csv(graphs_csv)
    col = "verified_graph_json" if "verified_graph_json" in df.columns else df.columns[0]
    out = {}
    for value in df[col]:
        try:
            obj = json.loads(value)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(obj, dict) and obj.get("image_path"):
            out[obj["image_path"]] = obj.get("graph", {})
    return out


def _render_graph(graph: dict) -> list[str]:
    lines = []
    barriers = graph.get("barriers", [])
    if barriers:
        lines.append("**Verified barriers:**")
        for b in barriers:
            groups = ", ".join(b.get("blocks_groups", [])) or "-"
            mit = ", ".join(b.get("mitigated_by", [])) or "-"
            lines.append(f"- `{b.get('id')}` {b.get('element','')} — blocks: {groups}; mitigated by: {mit}")
    if graph.get("absent_features"):
        lines.append(f"**Absent features:** {', '.join(str(f) for f in graph['absent_features'])}")
    if graph.get("occluded"):
        lines.append(f"**Occluded:** {', '.join(str(o) for o in graph['occluded'])}")
    if lines:
        lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items-csv", required=True)
    parser.add_argument("--graphs-csv", default=None)
    parser.add_argument("--output-md", required=True)
    args = parser.parse_args()

    items = _load_items(Path(args.items_csv))
    graphs = _load_graphs(Path(args.graphs_csv)) if args.graphs_csv else {}

    output_md = Path(args.output_md)
    md_parent = output_md.parent
    assets_dir = md_parent / f"{output_md.stem}_assets"

    by_image: dict[str, list[dict]] = {}
    order: list[str] = []
    for it in items:
        ip = it.get("image_path", "")
        if ip not in by_image:
            by_image[ip] = []
            order.append(ip)
        by_image[ip].append(it)

    lines = [f"# v3 Graph-Grounded Track B Review - {Path(args.items_csv).parent.name}", ""]
    lines.append(f"- Images: {len(order)} | Items: {len(items)}")
    lines.append("")

    for n, ip in enumerate(order, start=1):
        name = Path(str(ip)).name
        lines.append(f"## Image {n}: {name}")
        lines.append("")
        rel = _copy_image(ip, assets_dir, md_parent)
        if rel:
            lines.append(f"![{name}]({rel})")
            lines.append("")
        if ip in graphs:
            lines.extend(_render_graph(graphs[ip]))
        for k, it in enumerate(by_image[ip], start=1):
            gold = str(it.get("answer", "")).upper()
            depth = it.get("causal_depth", "")
            lines.append(f"### Item {k} — `{it.get('type','')}` (causal_depth {depth})")
            lines.append("")
            lines.append(f"**Q:** {it.get('question','')}")
            lines.append("")
            choices = it.get("choices", {}) if isinstance(it.get("choices"), dict) else {}
            lines.append("| | Option | Gold |")
            lines.append("|---|---|---|")
            for letter in LETTERS:
                text = str(choices.get(letter, "")).replace("|", "\\|")
                lines.append(f"| {letter} | {text} | {'**GOLD**' if letter == gold else ''} |")
            lines.append("")
            sf = it.get("source_fact_ids", [])
            if sf:
                lines.append(f"*source facts:* `{', '.join(str(x) for x in sf)}`")
                lines.append("")
        lines.append("---")
        lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(order)} images / {len(items)} items to {output_md}")


if __name__ == "__main__":
    main()
