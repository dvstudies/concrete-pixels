"""Render the question Swiss tournament as an HTML leaderboard: #1, #2, ... with
photo, stem, options (gold marked), type, points, and per-round placements."""

import argparse
import base64
import html
import io
import json
from pathlib import Path

import pandas as pd
from PIL import Image


def _thumb(image_path: str, max_width: int = 640) -> str | None:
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
    parser.add_argument("--column", default="question_tournament")
    parser.add_argument("--output-html", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.tournament_csv)
    items = [json.loads(x) for x in df[args.column]]
    items.sort(key=lambda o: o.get("final_rank", 10**6))

    sections = []
    for o in items:
        rank = o.get("final_rank", "?")
        adv = o.get("advanced", False)
        gold = str(o.get("answer", "?")).upper()
        choices = o.get("choices", {}) if isinstance(o.get("choices"), dict) else {}
        opts = "".join(
            f'<div class="opt {"gold" if letter == gold else ""}"><b>{letter})</b> '
            f"{html.escape(str(choices.get(letter, '')))}</div>"
            for letter in ["A", "B", "C", "D"]
        )
        rounds = " · ".join(
            f"R{r.get('round')}: {r.get('rank')}/{r.get('group_size')}" for r in o.get("tournament_rounds", [])
        )
        thumb = _thumb(o.get("image_path", ""))
        img_tag = f'<img src="{thumb}">' if thumb else ""
        nav = html.escape(str(o.get("navigation", "")))
        nav_html = f'<p class="nav"><b>Navigation:</b> {nav}</p>' if nav else ""
        sections.append(f"""
<section class="{'top' if adv else 'rest'}">
  <h2>#{rank} <span class="pts">{o.get('points', 0):.0f} pt</span>
      <span class="type">[{html.escape(str(o.get('type', '?')))}]</span>
      {'<span class="badge">TOP</span>' if adv else ''}</h2>
  {img_tag}
  {nav_html}
  <p class="stem">{html.escape(str(o.get('question', '')))}</p>
  {opts}
  <p class="meta">{html.escape(str(o.get('image_name', '')))} · rounds: {html.escape(rounds)}</p>
</section>""")

    n_top = sum(1 for o in items if o.get("advanced"))
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Question tournament — ranked</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#14171a; color:#e8e6e3; max-width: 860px; margin:0 auto; padding:24px; }}
h1 {{ font-size:22px; }}
section {{ background:#1d2126; border-radius:10px; padding:18px 20px; margin:18px 0; border-left:4px solid #555; }}
section.top {{ border-left-color:#c9a53c; }}
h2 {{ font-size:18px; margin-top:0; }}
.pts {{ color:#c9a53c; font-size:14px; }} .type {{ color:#8fa8bd; font-size:13px; }}
.badge {{ background:#5d5127; color:#f0e6bd; font-size:12px; padding:2px 8px; border-radius:10px; }}
img {{ max-width:100%; border-radius:6px; margin:8px 0; }}
.nav {{ color:#9fb8ad; font-size:14px; }}
.stem {{ font-size:16px; font-weight:600; }}
.opt {{ padding:7px 10px; margin:4px 0; background:#242a31; border-radius:6px; }}
.opt.gold {{ background:#2e5d36; }}
.meta {{ color:#77716a; font-size:12px; }}
</style></head><body>
<h1>Question Swiss tournament — {len(items)} gate-passed originals ranked, top {n_top} marked</h1>
{"".join(sections)}
</body></html>"""
    out = Path(args.output_html)
    out.write_text(page, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB, {len(items)} items)")


if __name__ == "__main__":
    main()
