"""Render a self-contained HTML review of raw single-step MCQA generations.

One section per image: thumbnail on top, the 8 parsed questions underneath
with the gold option highlighted, plus decidability and distractor failure
modes. Falls back to preformatted raw text when a row cannot be parsed.
"""

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

ITEM_RE = re.compile(r"Q(\d+)\s*\[([a-z-]+(?:\s*,\s*(?:DERIVE|GIVEN))?)\]:(.*?)(?=Q\d+\s*\[|\Z)", re.S)
OPTION_RE = re.compile(r"^\s*([A-D])\)\s*(.+)$", re.M)


def _thumbnail_data_url(image_path: str, max_width: int) -> str | None:
    source = Path(image_path).expanduser()
    if not source.is_file():
        return None
    with Image.open(source) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _render_item(number: str, item_type: str, body: str) -> str:
    stem = OPTION_RE.split(body, maxsplit=1)[0].strip()
    correct = re.search(r"Correct:\s*([A-D])", body)
    gold = correct.group(1) if correct else "?"
    decid = re.search(r"Decidability:\s*(.+)", body)
    modes = re.search(r"Distractor failure modes:\s*(\[.*?\])", body, re.S)
    options = []
    for letter, text in OPTION_RE.findall(body):
        cls = "opt gold" if letter == gold else "opt"
        options.append(f'<div class="{cls}"><b>{letter})</b> {html.escape(text.strip())}</div>')
    parts = [
        f'<div class="item"><div class="qhead"><span class="qnum">Q{number}</span>'
        f'<span class="qtype">{html.escape(item_type)}</span></div>',
        f'<div class="stem">{html.escape(stem)}</div>',
        *options,
    ]
    if decid:
        parts.append(f'<div class="note"><b>Decidability:</b> {html.escape(decid.group(1).strip())}</div>')
    if modes:
        parts.append(f'<div class="note"><b>Failure modes:</b> {html.escape(modes.group(1).strip())}</div>')
    parts.append("</div>")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mcqa-csv", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--mcqa-column", default="raw_accessibility_mcqa")
    parser.add_argument("--thumb-width", type=int, default=720)
    args = parser.parse_args()

    df = pd.read_csv(args.mcqa_csv)
    sections = []
    for index, row in df.iterrows():
        image = json.loads(row[args.image_column])
        text = str(row[args.mcqa_column])
        data_url = _thumbnail_data_url(image["image_path"], args.thumb_width)
        img_tag = f'<img src="{data_url}" alt="">' if data_url else '<div class="missing">image not found</div>'
        items = ITEM_RE.findall(text)
        if items:
            body = "".join(_render_item(n, t, b) for n, t, b in items)
        else:
            body = f'<pre class="raw">{html.escape(text[:6000])}</pre>'
        sections.append(
            f"""
<section>
  <h2>#{index + 1} — {html.escape(image.get('image_name', ''))}</h2>
  {img_tag}
  <div class="items">{body}</div>
</section>"""
        )

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Raw MCQA review</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #15171a; color: #ddd; margin: 16px auto; max-width: 980px; }}
h1 {{ font-size: 18px; }}
h2 {{ font-size: 14px; color: #9ab; word-break: break-all; margin: 28px 0 8px; }}
section img {{ width: 100%; max-width: 720px; border-radius: 6px; display: block; }}
.items {{ margin-top: 10px; }}
.item {{ background: #1f2226; border: 1px solid #333; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; }}
.qhead {{ display: flex; gap: 8px; margin-bottom: 6px; }}
.qnum {{ font-weight: 700; }}
.qtype {{ font-size: 11px; background: #2a3340; color: #9cf; border-radius: 10px; padding: 2px 8px; }}
.stem {{ margin-bottom: 8px; }}
.opt {{ padding: 3px 8px; border-radius: 4px; }}
.opt.gold {{ background: #24432a; border: 1px solid #3a7d44; }}
.note {{ margin-top: 6px; color: #999; font-size: 12px; }}
.raw {{ white-space: pre-wrap; font-size: 12px; color: #c66; }}
.missing {{ padding: 40px; text-align: center; color: #a66; }}
</style></head>
<body>
<h1>Raw MCQA review — {len(df)} images ({html.escape(args.mcqa_csv)})</h1>
{''.join(sections)}
</body></html>"""

    out = Path(args.output_html)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(df)} images)")


if __name__ == "__main__":
    main()
