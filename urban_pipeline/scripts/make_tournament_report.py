"""Render a self-contained HTML review of the Swiss image tournament.

Shows every image as a thumbnail ordered by final rank, with points,
per-round group ranks, and an ADVANCED badge for tournament winners.
Thumbnails are embedded base64 so the file opens anywhere (VS Code over SSH).
"""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def _thumbnail_data_url(image_path: str, max_width: int) -> str | None:
    source = Path(image_path).expanduser()
    if not source.is_file():
        return None
    with Image.open(source) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tournament-csv", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--tournament-column", default="image_tournament")
    parser.add_argument("--thumb-width", type=int, default=480)
    args = parser.parse_args()

    df = pd.read_csv(args.tournament_csv)
    entries = [json.loads(cell) for cell in df[args.tournament_column]]
    entries.sort(key=lambda o: o.get("final_rank", 1 << 30))

    cards = []
    for entry in entries:
        rank = entry.get("final_rank", "?")
        advanced = bool(entry.get("advanced"))
        rounds = entry.get("rounds", [])
        round_text = " · ".join(
            f"R{r['round']}: {r['rank']}/{r['group_size']}" + (" (fallback)" if r.get("error") else "")
            for r in rounds
        )
        data_url = _thumbnail_data_url(entry["image_path"], args.thumb_width)
        img_tag = (
            f'<img src="{data_url}" alt="">'
            if data_url
            else '<div class="missing">image not found</div>'
        )
        badge = '<span class="badge win">ADVANCED</span>' if advanced else '<span class="badge out">eliminated</span>'
        cards.append(
            f"""
<div class="card {'advanced' if advanced else ''}">
  <div class="head"><span class="rank">#{rank}</span> {badge}
    <span class="pts">{entry.get('points', 0):.0f} pts</span></div>
  {img_tag}
  <div class="meta">{html.escape(round_text)}</div>
  <div class="name">{html.escape(entry.get('image_name', ''))}</div>
</div>"""
        )

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Image tournament</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #15171a; color: #ddd; margin: 16px; }}
h1 {{ font-size: 18px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 14px; }}
.card {{ background: #1f2226; border: 1px solid #333; border-radius: 8px; padding: 10px; }}
.card.advanced {{ border-color: #3a7d44; }}
.card img {{ width: 100%; border-radius: 4px; display: block; }}
.head {{ display: flex; align-items: center; gap: 8px; margin-bottom: 8px; }}
.rank {{ font-size: 18px; font-weight: 700; }}
.pts {{ margin-left: auto; color: #aaa; }}
.badge {{ font-size: 11px; padding: 2px 7px; border-radius: 10px; }}
.badge.win {{ background: #2e5d36; color: #c9f0d0; }}
.badge.out {{ background: #4a3030; color: #d8b0b0; }}
.meta {{ margin-top: 8px; color: #9ab; font-size: 12px; }}
.name {{ margin-top: 4px; color: #777; font-size: 11px; word-break: break-all; }}
.missing {{ padding: 40px; text-align: center; color: #a66; }}
</style></head>
<body>
<h1>Swiss image tournament — {sum(1 for e in entries if e.get('advanced'))} of {len(entries)} advanced</h1>
<div class="grid">{''.join(cards)}</div>
</body></html>"""

    out = Path(args.output_html)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(entries)} images)")


if __name__ == "__main__":
    main()
