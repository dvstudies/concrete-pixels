"""Render Codex profile rounds (navigation + normal/wheelchair/blind questions)
as one HTML page for manual inspection: photo, route, then the three questions
side by side with gold marked. Optionally overlays eval verdicts (eval.json)."""

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

from PIL import Image

L = ["A", "B", "C", "D"]
DEC = json.JSONDecoder()


def last_json(text: str) -> dict | None:
    text = re.sub(r"[\x00-\x1f]", " ", text)  # in-string control chars -> legal whitespace
    best = None
    fallback = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = DEC.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if "questions" in obj and "navigation" in obj:
            best = obj
        elif "questions" in obj and fallback is None:
            # recovery: Codex sometimes forgets to close embodied_analysis, nesting
            # "questions" inside it and unbalancing the root object
            fallback = obj
    if best:
        return best
    if fallback:
        nav = re.search(r'"navigation"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
        return {
            "navigation": nav.group(1) if nav else "(unrecovered)",
            "embodied_analysis": {k: fallback[k] for k in ("normal", "wheelchair", "blind") if k in fallback},
            "questions": fallback["questions"],
        }
    return None


def thumb(image_path: str, max_width: int = 760) -> str | None:
    p = Path(image_path)
    if not p.is_file():
        return None
    with Image.open(p) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--title", default="Codex profile navigation questions")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    d = Path(args.dir)

    images = [x.strip() for x in (d / "top10.txt").read_text().splitlines() if x.strip()]
    evals = {}
    epath = d / "eval.json"
    if epath.exists():
        for r in json.load(open(epath)):
            if r.get("status") == "ok":
                evals[(r["img"], r["profile"])] = r

    sections = []
    parsed_n = 0
    for i, image_path in enumerate(images[: args.n], start=1):
        raw_file = d / f"q{i:02d}.out"
        raw = raw_file.read_text(errors="replace") if raw_file.exists() else ""
        obj = last_json(raw)
        name = Path(image_path).name
        img_tag = f'<img src="{thumb(image_path)}">' if thumb(image_path) else ""
        if not obj:
            sections.append(
                f'<section class="bad"><h2>#{i} — {html.escape(name)}</h2>{img_tag}'
                f'<p class="fail">PARSE FAILURE</p><pre>{html.escape(raw[-1200:])}</pre></section>'
            )
            continue
        parsed_n += 1
        analyses = obj.get("embodied_analysis", {}) if isinstance(obj.get("embodied_analysis"), dict) else {}
        if not analyses:  # flat schema: analysis_normal / analysis_wheelchair / analysis_blind
            analyses = {p: obj.get(f"analysis_{p}", "") for p in ("normal", "wheelchair", "blind")}
        cols = []
        for profile in ("normal", "wheelchair", "blind"):
            q = obj["questions"].get(profile) or {}
            ch = q.get("choices") or {}
            gold = str(q.get("answer", "?")).upper()
            opts = "".join(
                f'<div class="opt {"gold" if k == gold else ""}"><b>{k})</b> {html.escape(str(ch.get(k, "")))}</div>'
                for k in L
            )
            ev = evals.get((i, profile))
            chip = (
                f'<span class="ev {ev["verdict"].lower()}">{ev["verdict"].replace("_", "-").lower()}</span>'
                if ev
                else ""
            )
            rationale = html.escape(str(q.get("rationale", "")))
            analysis = html.escape(str(analyses.get(profile, "")))
            analysis_html = (
                f'<details><summary>embodied analysis</summary><p class="ana">{analysis}</p></details>'
                if analysis
                else ""
            )
            cols.append(f"""
<div class="col">
  <h3>{profile} {chip}</h3>
  {analysis_html}
  <p class="stem">{html.escape(str(q.get('question', '')))}</p>
  {opts}
  <details><summary>rationale</summary><p class="rat">{rationale}</p></details>
</div>""")
        sections.append(f"""
<section>
  <h2>#{i} — {html.escape(name)}</h2>
  {img_tag}
  <p class="nav"><b>Navigation:</b> {html.escape(str(obj.get('navigation', '')))}</p>
  <div class="cols">{''.join(cols)}</div>
</section>""")

    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>{html.escape(args.title)}</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#14171a; color:#e8e6e3; max-width:1280px; margin:0 auto; padding:24px; }}
h1 {{ font-size:22px; }}
section {{ background:#1d2126; border-radius:10px; padding:18px 20px; margin:20px 0; border-left:4px solid #3a7d44; }}
section.bad {{ border-left-color:#8a3535; }}
img {{ max-width:100%; border-radius:6px; margin:8px 0; }}
.nav {{ color:#9fb8ad; }}
.cols {{ display:flex; gap:14px; align-items:flex-start; }}
.col {{ flex:1; background:#181c20; border-radius:8px; padding:12px; }}
h3 {{ margin:2px 0 8px; font-size:15px; color:#c9d4de; }}
.stem {{ font-size:14px; font-weight:600; }}
.opt {{ padding:6px 8px; margin:4px 0; background:#242a31; border-radius:6px; font-size:13px; }}
.opt.gold {{ background:#2e5d36; }}
.rat {{ color:#b9b4ac; font-size:12.5px; }}
.ana {{ color:#9fb8ad; font-size:12.5px; font-style:italic; }}
.ev {{ font-size:10px; padding:2px 7px; border-radius:9px; vertical-align:middle; }}
.ev.true_leak, .ev.true-leak {{ background:#5d2e2e; color:#f0c9c9; }}
.ev.borderline {{ background:#5d5127; color:#f0e6bd; }}
.ev.blind_proof, .ev.blind-proof {{ background:#2e5d36; color:#c9f0d0; }}
.fail {{ color:#e08a8a; font-weight:700; }}
pre {{ white-space:pre-wrap; font-size:11px; }}
details summary {{ cursor:pointer; color:#8fa8bd; font-size:12px; }}
</style></head><body>
<h1>{html.escape(args.title)} ({parsed_n}/{len(images[:args.n])} parsed)</h1>
{"".join(sections)}
</body></html>"""
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size/1e6:.1f} MB, {parsed_n} parsed)")


if __name__ == "__main__":
    main()
