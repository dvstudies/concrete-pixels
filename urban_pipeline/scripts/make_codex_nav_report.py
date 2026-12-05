"""Render the Codex-crafted navigation questions as one HTML page for manual inspection.

Pairs outputs/codex_nav/qNN.out (Codex exec output; last JSON object is the item)
with the images listed in outputs/codex_nav/top10.txt, embeds each photo as a
base64 thumbnail, and shows navigation, stem, options (gold marked), rationale.
Parse failures are shown with their raw output so nothing is silently dropped.
"""

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="outputs/codex_nav")
parser.add_argument("--out", default="outputs/codex_nav_review_zurich.html")
parser.add_argument("--title", default="Codex navigation questions — Zurich top-10")
_args = parser.parse_args()
DIR = Path(_args.dir)
OUT = Path(_args.out)


def _thumb(image_path: str, max_width: int = 720) -> str:
    with Image.open(image_path) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _last_json(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "question" in obj and "choices" in obj:
            best = obj
    return best


def main() -> None:
    images = [line.strip() for line in (DIR / "top10.txt").read_text().splitlines() if line.strip()]
    sections = []
    parsed_n = 0
    for i, image_path in enumerate(images, start=1):
        out_file = DIR / f"q{i:02d}.out"
        raw = out_file.read_text(errors="replace") if out_file.exists() else "(missing output file)"
        item = _last_json(raw)
        name = Path(image_path).name
        img_tag = f'<img src="{_thumb(image_path)}" alt="{html.escape(name)}">'
        if item:
            parsed_n += 1
            gold = str(item.get("answer", "?")).strip().upper()
            choices = item.get("choices", {}) if isinstance(item.get("choices"), dict) else {}
            opts = "".join(
                f'<div class="opt {"gold" if letter == gold else ""}"><b>{letter})</b> '
                f"{html.escape(str(choices.get(letter, '')))}</div>"
                for letter in ["A", "B", "C", "D"]
            )
            body = f"""
  <p class="nav"><b>Navigation:</b> {html.escape(str(item.get("navigation", "")))}</p>
  <p class="stem">{html.escape(str(item.get("question", "")))}</p>
  {opts}
  <p class="rat"><b>Rationale:</b> {html.escape(str(item.get("rationale", "")))}</p>"""
        else:
            body = f'<p class="fail">PARSE FAILURE — raw output:</p><pre>{html.escape(raw[-1500:])}</pre>'
        sections.append(
            f'<section class="{"ok" if item else "bad"}"><h2>#{i} — {html.escape(name)}</h2>{img_tag}{body}</section>'
        )

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>{html.escape(_args.title)}</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#14171a; color:#e8e6e3; max-width: 860px; margin: 0 auto; padding: 24px; }}
h1 {{ font-size: 22px; }}
section {{ background:#1d2126; border-radius:10px; padding:18px 20px; margin:18px 0; border-left:4px solid #3a7d44; }}
section.bad {{ border-left-color:#8a3535; }}
img {{ max-width:100%; border-radius:6px; margin:8px 0; }}
.nav {{ color:#9fb8ad; }}
.stem {{ font-size:17px; font-weight:600; }}
.opt {{ padding:7px 10px; margin:4px 0; background:#242a31; border-radius:6px; }}
.opt.gold {{ background:#2e5d36; }}
.rat {{ color:#b9b4ac; font-size: 14px; }}
.fail {{ color:#e08a8a; font-weight:700; }}
pre {{ white-space: pre-wrap; font-size: 12px; color:#c9c4bc; }}
</style></head><body>
<h1>{html.escape(_args.title)} ({parsed_n}/{len(images)} parsed)</h1>
{"".join(sections)}
</body></html>"""
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size/1e6:.1f} MB, {parsed_n}/{len(images)} parsed)")


if __name__ == "__main__":
    main()
