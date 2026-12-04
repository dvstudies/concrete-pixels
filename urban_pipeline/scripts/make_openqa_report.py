"""Render a self-contained HTML review of judged open-ended Q&A items.

Grouped by image: thumbnail on top, each item below with question, reference
answer, acceptable paraphrases, navigation, grounding, certainty, and the
ambiguity judge's verdict and reasoning.
"""

import argparse
import base64
import html
import io
import json
import sys
import csv
from pathlib import Path

from PIL import Image

csv.field_size_limit(sys.maxsize)


def _thumb(image_path: str, max_width: int = 760) -> str | None:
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judged-csv", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--column", default="item_judged")
    args = parser.parse_args()

    items = []
    for row in csv.DictReader(open(args.judged_csv)):
        obj = json.loads(row[args.column])
        if "type" in obj:
            items.append(obj)

    by_image: dict[str, list] = {}
    for item in items:
        by_image.setdefault(item["image_path"], []).append(item)

    passed = sum(1 for i in items if i.get("alive"))
    sections = []
    for image_path, group in by_image.items():
        thumb = _thumb(image_path)
        img_tag = f'<img src="{thumb}" alt="">' if thumb else ""
        cards = []
        for item in group:
            verdict = item.get("gates", {}).get("ambiguity_judge", {})
            ok = item.get("alive")
            badge = '<span class="badge ok">JUDGE PASS</span>' if ok else '<span class="badge ko">JUDGE FAIL</span>'
            failed = ", ".join(str(c) for c in verdict.get("failed_checks", []) or [])
            cards.append(f"""
<div class="item {'ok' if ok else 'ko'}">
  <div class="head">{badge}<span class="type">{html.escape(item.get('type',''))}, {html.escape(item.get('mode',''))}</span>
    <span class="cert">certainty {item.get('certainty','?')}%</span></div>
  <div class="q">{html.escape(item.get('question',''))}</div>
  <div class="a"><b>Answer:</b> {html.escape(item.get('answer_text',''))}</div>
  <div class="meta"><b>Acceptable:</b> {html.escape(' ; '.join(item.get('acceptable', [])))}</div>
  <div class="meta"><b>Navigation:</b> {html.escape(item.get('navigation',''))}</div>
  <div class="meta"><b>Grounding:</b> {html.escape(' ; '.join(item.get('verification_conditions', [])))}</div>
  <div class="meta"><b>Decidability:</b> {html.escape(item.get('decidability',''))}</div>
  <div class="verdict"><b>Judge:</b> {html.escape(verdict.get('reason',''))}{(' — failed: ' + html.escape(failed)) if failed else ''}</div>
</div>""")
        name = Path(image_path).name
        sections.append(f'<section><h2>{html.escape(name)}</h2>{img_tag}{"".join(cards)}</section>')

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Open-ended Q&A review</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #15171a; color: #ddd; margin: 16px auto; max-width: 1000px; }}
h1 {{ font-size: 18px; }} h2 {{ font-size: 13px; color: #9ab; word-break: break-all; margin: 26px 0 8px; }}
section img {{ width: 100%; max-width: 760px; border-radius: 6px; display: block; margin-bottom: 8px; }}
.item {{ background: #1f2226; border: 1px solid #333; border-left: 4px solid #555; border-radius: 8px; padding: 10px 12px; margin-bottom: 10px; }}
.item.ok {{ border-left-color: #3a7d44; }} .item.ko {{ border-left-color: #8a3535; }}
.head {{ display: flex; gap: 8px; align-items: center; margin-bottom: 6px; font-size: 12px; }}
.badge {{ font-size: 11px; padding: 2px 8px; border-radius: 10px; font-weight: 700; }}
.badge.ok {{ background: #2e5d36; color: #c9f0d0; }} .badge.ko {{ background: #5d2e2e; color: #f0c9c9; }}
.type {{ background: #2a3340; color: #9cf; border-radius: 10px; padding: 2px 8px; font-size: 11px; }}
.cert {{ margin-left: auto; color: #999; }}
.q {{ font-size: 14px; margin-bottom: 6px; }}
.a {{ color: #bfe3bf; margin-bottom: 6px; }}
.meta {{ color: #999; font-size: 12px; margin-top: 2px; }}
.verdict {{ color: #c9b88a; font-size: 12px; margin-top: 6px; }}
</style></head>
<body><h1>Open-ended Q&A — {passed} judge-passed of {len(items)} items, {len(by_image)} images</h1>
{''.join(sections)}</body></html>"""

    out = Path(args.output_html)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(items)} items)")


if __name__ == "__main__":
    main()
