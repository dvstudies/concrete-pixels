"""Render Codex navigation maps as an inspectable HTML: each photo with its graph
drawn on top (nodes at frame coords, edges as lines), plus full node/edge tables.
Hovering a table row highlights the corresponding element on the image."""

import argparse
import base64
import html
import io
import json
import re
from pathlib import Path

from PIL import Image

DEC = json.JSONDecoder()

EDGE_COLORS = {
    "walk_along": "#5aa9e6", "cross": "#e6c85a", "climb_up": "#e67e5a",
    "descend": "#b58ae6", "pass_beside": "#7ee08a", "pass_through": "#8ad4e0",
    "approach": "#c0c0c0",
}


def last_json(text: str) -> dict | None:
    text = re.sub(r"[\x00-\x1f]", " ", text)
    best = None
    for m in re.finditer(r"\{", text):
        try:
            obj, _ = DEC.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "nodes" in obj and "edges" in obj:
            best = obj
    return best


def thumb(image_path: str, max_width: int = 980) -> tuple[str, float] | None:
    p = Path(image_path)
    if not p.is_file():
        return None
    with Image.open(p) as img:
        img = img.convert("RGB")
        if img.width > max_width:
            img = img.resize((max_width, int(img.height * max_width / img.width)))
        ratio = img.height / img.width
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=84)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii"), ratio


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""))


def normalize_verdict(v) -> str:
    """Accept 'ok - reason' strings or {'verdict'|'status': .., 'reason': ..} objects."""
    if isinstance(v, dict):
        head = str(v.get("verdict") or v.get("status") or "")
        reason = str(v.get("reason") or v.get("why") or "")
        return f"{head} - {reason}" if reason else head
    return str(v or "")


def verdict_cell(v) -> str:
    s = normalize_verdict(v)
    low = s.lower()
    cls = "ok" if low.startswith("ok") else ("blocked" if low.startswith("block") else "caution")
    return f'<td class="v {cls}">{esc(s)}</td>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/codex_navmap")
    parser.add_argument("--out", default="outputs/codex_navmap_review_zurich.html")
    parser.add_argument("--n", type=int, default=10)
    args = parser.parse_args()
    d = Path(args.dir)
    images = [x.strip() for x in (d / "top10.txt").read_text().splitlines() if x.strip()]

    sections = []
    parsed_n = 0
    for i, image_path in enumerate(images[: args.n], start=1):
        f = d / f"q{i:02d}.out"
        raw = f.read_text(errors="replace") if f.exists() else ""
        obj = last_json(raw)
        name = Path(image_path).name
        t = thumb(image_path)
        if not obj or not t:
            sections.append(
                f'<section class="bad"><h2>#{i} — {esc(name)}</h2>'
                f'<p class="fail">PARSE FAILURE</p><pre>{esc(raw[-1000:])}</pre></section>'
            )
            continue
        parsed_n += 1
        img_b64, ratio = t
        nodes = [n for n in obj.get("nodes", []) if isinstance(n, dict)]
        edges = [e for e in obj.get("edges", []) if isinstance(e, dict)]
        pos = {}
        for n in nodes:
            try:
                pos[n.get("id")] = (max(0.0, min(1.0, float(n.get("frame_x")))) * 100,
                                    max(0.0, min(1.0, float(n.get("frame_y")))) * 100)
            except (TypeError, ValueError):
                pos[n.get("id")] = None

        svg_edges = []
        for k, e in enumerate(edges):
            a, b = pos.get(e.get("from")), pos.get(e.get("to"))
            if not a or not b:
                continue
            color = EDGE_COLORS.get(str(e.get("action")), "#999")
            wheel = normalize_verdict(e.get("wheelchair", "")).lower()
            dash = ' stroke-dasharray="2.2,1.4"' if wheel.startswith("block") else ""
            stroke_w = 0.55 if not wheel.startswith("block") else 0.7
            title = f'{e.get("from")}->{e.get("to")} {e.get("action")} via {e.get("via")}'
            svg_edges.append(
                f'<line id="s{i}e{k}" x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" '
                f'stroke="{color}" stroke-width="{stroke_w}"{dash} opacity="0.85"><title>{esc(title)}</title></line>'
            )
        svg_nodes = []
        for j, n in enumerate(nodes, start=1):
            p = pos.get(n.get("id"))
            if not p:
                continue
            svg_nodes.append(
                f'<g id="s{i}n{esc(n.get("id"))}"><circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="1.6" fill="#ff5470" '
                f'stroke="#fff" stroke-width="0.35"><title>{esc(n.get("id"))}: {esc(n.get("label"))}</title></circle>'
                f'<text x="{p[0]:.1f}" y="{p[1] - 2.3:.1f}" font-size="2.6" text-anchor="middle" fill="#fff" '
                f'stroke="#000" stroke-width="0.12" paint-order="stroke">{j}</text></g>'
            )

        node_rows = "".join(
            f'<tr data-target="s{i}n{esc(n.get("id"))}"><td><b>{j}</b> {esc(n.get("id"))}</td>'
            f'<td>{esc(n.get("label"))}</td><td>{esc(n.get("kind"))}</td>'
            f'<td>{esc(n.get("appearance"))}</td><td>{esc(n.get("ground"))}</td>'
            f'<td>{esc(n.get("function"))}</td><td>{esc(n.get("access_notes"))}</td></tr>'
            for j, n in enumerate(nodes, start=1)
        )
        edge_rows = "".join(
            f'<tr data-target="s{i}e{k}"><td>{esc(e.get("from"))} → {esc(e.get("to"))}</td>'
            f'<td class="act" style="color:{EDGE_COLORS.get(str(e.get("action")), "#999")}">{esc(e.get("action"))}</td>'
            f'<td>{esc(e.get("via"))}</td><td>{esc(e.get("surface"))}</td><td>{esc(e.get("incline"))}</td>'
            f'<td>{esc(e.get("width"))}</td><td>{esc(e.get("obstacles"))}</td>'
            + verdict_cell(e.get("walker")) + verdict_cell(e.get("wheelchair")) + verdict_cell(e.get("blind"))
            + f'<td class="ev">{esc(e.get("evidence"))}</td></tr>'
            for k, e in enumerate(edges)
        )

        sections.append(f"""
<section>
  <h2>#{i} — {esc(name)}</h2>
  <p class="sum">{esc(obj.get('scene_summary', ''))}</p>
  <div class="mapwrap">
    <img src="{img_b64}">
    <svg viewBox="0 0 100 {100 * ratio:.1f}" preserveAspectRatio="none">{''.join(svg_edges)}{''.join(svg_nodes)}</svg>
  </div>
  <h3>Nodes ({len(nodes)})</h3>
  <table><tr><th>id</th><th>label</th><th>kind</th><th>appearance</th><th>ground</th><th>function</th><th>access notes</th></tr>{node_rows}</table>
  <h3>Edges ({len(edges)})</h3>
  <table><tr><th>link</th><th>action</th><th>via</th><th>surface</th><th>incline</th><th>width</th><th>obstacles</th><th>walker</th><th>wheelchair</th><th>blind</th><th>evidence</th></tr>{edge_rows}</table>
</section>""")

    legend = " ".join(
        f'<span class="chip" style="border-color:{c}">{a}</span>' for a, c in EDGE_COLORS.items()
    )
    page = f"""<!doctype html><html><head><meta charset="utf-8">
<title>Codex navigation maps — Zurich top-10</title>
<style>
body {{ font-family: system-ui, sans-serif; background:#14171a; color:#e8e6e3; max-width:1250px; margin:0 auto; padding:24px; }}
h1 {{ font-size:22px; }} h2 {{ font-size:18px; }} h3 {{ font-size:14px; color:#9fb8ad; margin:14px 0 6px; }}
section {{ background:#1d2126; border-radius:10px; padding:18px 20px; margin:22px 0; border-left:4px solid #3a7d44; }}
section.bad {{ border-left-color:#8a3535; }}
.sum {{ color:#9fb8ad; font-style:italic; }}
.mapwrap {{ position:relative; display:inline-block; max-width:100%; }}
.mapwrap img {{ display:block; max-width:100%; border-radius:6px; }}
.mapwrap svg {{ position:absolute; inset:0; width:100%; height:100%; }}
table {{ border-collapse:collapse; width:100%; font-size:12px; margin-bottom:8px; }}
th, td {{ border:1px solid #333; padding:5px 7px; text-align:left; vertical-align:top; }}
th {{ background:#22272d; color:#c9d4de; }}
tr:hover {{ background:#242a31; }}
td.v.ok {{ color:#7ee08a; }} td.v.caution {{ color:#e6c85a; }} td.v.blocked {{ color:#ff7a7a; }}
td.ev {{ color:#95908a; font-size:11.5px; }}
.chip {{ border:1.5px solid; border-radius:9px; padding:1px 8px; font-size:11px; margin-right:6px; }}
.fail {{ color:#e08a8a; font-weight:700; }} pre {{ white-space:pre-wrap; font-size:11px; }}
</style></head><body>
<h1>Codex navigation maps — Zurich tournament top-10 ({parsed_n}/{len(images[:args.n])} parsed)</h1>
<p>{legend} <span class="chip" style="border-color:#ff7a7a">dashed = wheelchair blocked</span></p>
{"".join(sections)}
<script>
document.querySelectorAll('tr[data-target]').forEach(tr => {{
  const el = () => document.getElementById(tr.dataset.target);
  tr.addEventListener('mouseenter', () => {{ const e = el(); if (e) {{ e.setAttribute('filter',''); e.style.outline=''; e.querySelectorAll('circle,line').forEach(x=>x.setAttribute('stroke-width', 1.4)); if(e.tagName==='line') e.setAttribute('stroke-width', 1.6); }} }});
  tr.addEventListener('mouseleave', () => {{ const e = el(); if (e) {{ e.querySelectorAll('circle,line').forEach(x=>x.setAttribute('stroke-width', 0.35)); if(e.tagName==='line') e.setAttribute('stroke-width', 0.55); }} }});
}});
</script>
</body></html>"""
    Path(args.out).write_text(page, encoding="utf-8")
    print(f"wrote {args.out} ({Path(args.out).stat().st_size/1e6:.1f} MB, {parsed_n} parsed)")


if __name__ == "__main__":
    main()
