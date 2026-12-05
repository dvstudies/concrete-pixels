#!/usr/bin/env python3
"""Export NUMQA question JSONs (art_scene_graph gridqa output) into the item-dict
CSV consumed by PrebuiltItemLoader -> gates -> question tournament.

The item's image_path points at the SEGMENTED overlay (numbered masks): stems
reference objects as (n), so every downstream judge must see the numbered picture.
"""

import argparse
import csv
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gridqa-dir", default="/home/rtx6000/andrea_alf/art_scene_graph/output_zurich_v3/gridqa")
    ap.add_argument("--overlays-dir", default="/home/rtx6000/andrea_alf/art_scene_graph/output_zurich_v3/overlays")
    ap.add_argument("--out-csv", default="outputs/numqa_items_zurich.csv")
    args = ap.parse_args()

    rows = []
    skipped = 0
    for f in sorted(Path(args.gridqa_dir).glob("*.json")):
        qa = json.loads(f.read_text())
        qid = qa.get("qid", f.stem)
        overlay = Path(args.overlays_dir) / f"{qid}.jpg"
        if qa.get("error") or not qa.get("questions") or not overlay.exists():
            skipped += 1
            continue
        path = qa.get("path") or {}
        for i, q in enumerate(qa["questions"], 1):
            choices = q.get("choices", {})
            if len(choices) != 4 or str(q.get("answer", "")).upper() not in "ABCD":
                skipped += 1
                continue
            rows.append({
                "image_path": str(overlay),
                "image_name": overlay.name,
                "item_id": f"{qid}::N{i}",
                "type": "numqa",
                "mode": "NUMQA",
                "question": q.get("question", ""),
                "choices": choices,
                "answer": str(q["answer"]).upper(),
                "navigation": (f"from ({path.get('from')}) to ({path.get('to')})"
                               + ("" if path.get("possible", True) else " [journey not possible]")),
                "verification_conditions": [q.get("evidence", "")] if q.get("evidence") else [],
                "certainty": 95,
                "decidability": q.get("rationale", ""),
                "traveler": q.get("body", ""),
                "journey_possible": bool(path.get("possible", True)),
                "alive": True,
                "gates": {},
            })
    out = Path(args.out_csv)
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["item"])
        w.writeheader()
        for r in rows:
            w.writerow({"item": json.dumps(r, ensure_ascii=False)})
    print(f"wrote {out} ({len(rows)} items, {skipped} skipped)")


if __name__ == "__main__":
    main()
