"""Render a self-contained HTML review of the adversarial refinement loop.

For every (image, question) couple: the photo, the ORIGINAL item, the FINAL
item after refinement, pass/dead status, attempts used, and the per-gate
"why it was easy" critiques from each attack round.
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

ITEM_RE = re.compile(r"Q(\d+)\s*\[([a-z-]+)(?:\s*,\s*(?:DERIVE|GIVEN))?\]:(.*?)(?=Q\d+\s*\[|\Z)", re.S)
OPTION_RE = re.compile(r"^\s*([A-D])\)\s*(.+)$", re.M)


def _thumb(image_path: str, max_width: int = 560) -> str | None:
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


def _load_originals(winners_csv: str) -> dict:
    originals = {}
    df = pd.read_csv(winners_csv)
    for _, row in df.iterrows():
        image = json.loads(row["image"])
        for number, item_type, body in ITEM_RE.findall(str(row["raw_accessibility_mcqa"])):
            stem = OPTION_RE.split(body, maxsplit=1)[0].strip()
            options = dict(OPTION_RE.findall(body))
            answer = re.search(r"Correct:\s*([A-D])", body)
            originals[f"{image.get('image_name', 'img')}::Q{number}"] = {
                "question": stem,
                "choices": options,
                "answer": answer.group(1) if answer else "?",
            }
    return originals


def _options_html(choices: dict, gold: str) -> str:
    return "".join(
        f'<div class="opt {"gold" if letter == gold else ""}"><b>{letter})</b> {html.escape(str(text).strip())}</div>'
        for letter, text in sorted(choices.items())
    )


def _critiques_html(history: list) -> str:
    blocks = []
    for round_entry in history:
        whys = []
        for gate, verdict in round_entry.get("attacks", {}).items():
            if verdict.get("eliminated"):
                why = verdict.get("why_easy", "")
                whys.append(f"<li><b>{html.escape(gate)}</b>: {html.escape(why) or '(no reason captured)'}</li>")
        if whys:
            blocks.append(
                f'<div class="round">attempt {round_entry.get("attempt", "?")} rejected by:<ul>{"".join(whys)}</ul></div>'
            )
    return "".join(blocks) or '<div class="round clean">passed on first attack round - no critiques</div>'


def _certainty_summary(items: list) -> str:
    by_status: dict[str, list[int]] = {}
    for item in items:
        certainty = item.get("certainty")
        if isinstance(certainty, int):
            by_status.setdefault(item.get("status", "?"), []).append(certainty)
    if not by_status:
        return ""
    parts = [
        f"{status}: mean {sum(values) / len(values):.1f}% (n={len(values)})"
        for status, values in sorted(by_status.items())
    ]
    return f'<p class="certsum">Self-verbalized certainty by outcome — {" · ".join(parts)}</p>'


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refined-csv", required=True)
    parser.add_argument("--winners-csv", required=True)
    parser.add_argument("--output-html", required=True)
    parser.add_argument("--refined-column", default="item_refined")
    parser.add_argument(
        "--tournament-csv",
        default=None,
        help="question tournament CSV; passed items get their points/rank chip (default: auto-detect question_tournament_*.csv alongside the refined CSV)",
    )
    args = parser.parse_args()

    originals = _load_originals(args.winners_csv)
    df = pd.read_csv(args.refined_csv)
    items = [json.loads(cell) for cell in df[args.refined_column]]

    # tournament points, keyed by item_id (default behavior: show them when available)
    tournament: dict[str, dict] = {}
    tpath = args.tournament_csv
    if tpath is None:
        candidates = sorted(Path(args.refined_csv).parent.glob("question_tournament_*.csv"))
        tpath = str(candidates[0]) if candidates else None
    if tpath and Path(tpath).exists():
        tdf = pd.read_csv(tpath)
        tcol = "question_tournament" if "question_tournament" in tdf.columns else tdf.columns[-1]
        for cell in tdf[tcol]:
            t = json.loads(cell)
            if isinstance(t, dict) and t.get("item_id"):
                tournament[t["item_id"]] = t

    passed = sum(1 for i in items if i.get("status") == "passed")
    dead = sum(1 for i in items if i.get("status") == "dead")
    discarded = sum(1 for i in items if i.get("status") == "discarded")

    thumbs: dict[str, str | None] = {}
    sections = []

    def _order(i: dict):
        # tournament items first, most points first; everything else after,
        # grouped by image as before
        t = tournament.get(i.get("item_id", ""))
        points = t.get("points", 0) if t else None
        return (
            0 if t else 1,
            -(points if points is not None else 0),
            t.get("final_rank", 10**6) if t else 10**6,
            i.get("image_name", ""),
            i.get("item_id", ""),
        )

    for item in sorted(items, key=_order):
        item_id = item.get("item_id", "?")
        original = originals.get(item_id)
        status = item.get("status", "?")
        attempts = item.get("refine_attempts", 0)
        image_path = item.get("image_path", "")
        if image_path not in thumbs:
            thumbs[image_path] = _thumb(image_path)
        img_tag = f'<img src="{thumbs[image_path]}" alt="">' if thumbs[image_path] else ""
        hallu = item.get("gates", {}).get("hallucination_check", {})
        hallu_note = (
            f'<div class="round"><b>hallucination check:</b> {html.escape(hallu.get("reason", ""))}</div>'
            if hallu.get("eliminated")
            else ""
        )
        changed = original and (
            original["question"] != item.get("question") or original["choices"] != item.get("choices")
        )
        orig_html = (
            f'<div class="panel"><h4>original</h4><div class="stem">{html.escape(original["question"])}</div>'
            f'{_options_html(original["choices"], original["answer"])}</div>'
            if original
            else '<div class="panel"><h4>original</h4><div class="stem">(not found)</div></div>'
        )
        final_title = "final (refined)" if changed else "final (unchanged)"
        final_html = (
            f'<div class="panel"><h4>{final_title}</h4><div class="stem">{html.escape(item.get("question", ""))}</div>'
            f'{_options_html(item.get("choices", {}), item.get("answer", "?"))}'
            f'<div class="note"><b>Decidability:</b> {html.escape(item.get("decidability", ""))}</div></div>'
        )
        certainty = item.get("certainty")
        certainty_chip = (
            f'<span class="cert {"hi" if certainty >= 95 else "mid"}">model certainty {certainty}%</span>'
            if isinstance(certainty, int)
            else ""
        )
        tinfo = tournament.get(item_id)
        tournament_chip = (
            f'<span class="tpts">tournament #{tinfo.get("final_rank", "?")} · {tinfo.get("points", 0):.0f} pt</span>'
            if tinfo
            else ""
        )
        sections.append(
            f"""
<section class="{status}">
  <div class="header"><span class="badge {status}">{status.upper()}</span>
    <span class="attempts">{attempts} refinement{'s' if attempts != 1 else ''}</span>
    <span class="type">{html.escape(item.get('type', ''))}</span>
    {certainty_chip}
    {tournament_chip}
    <span class="iid">{html.escape(item_id)}</span></div>
  <div class="row">{img_tag}<div class="panels">{orig_html}{final_html}</div></div>
  {hallu_note}
  <details><summary>attack critiques ({attempts + 1} round{'s' if attempts else ''})</summary>
  {_critiques_html(item.get('history', []))}</details>
</section>"""
        )

    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Adversarial refinement review</title>
<style>
body {{ font-family: system-ui, sans-serif; background: #15171a; color: #ddd; margin: 16px auto; max-width: 1240px; }}
h1 {{ font-size: 18px; }}
section {{ background: #1d2024; border: 1px solid #333; border-radius: 8px; padding: 12px; margin-bottom: 16px; }}
section.passed {{ border-left: 4px solid #3a7d44; }}
section.dead {{ border-left: 4px solid #8a3535; }}
section.discarded {{ border-left: 4px solid #8a6a35; }}
.badge.discarded {{ background: #5d4a2e; color: #f0e0c9; }}
.cert {{ font-size: 11px; padding: 2px 8px; border-radius: 10px; }}
.tpts {{ font-size: 11px; padding: 2px 8px; border-radius: 10px; background: #5d5127; color: #f0e6bd; font-weight: 700; }}
.cert.hi {{ background: #2a4030; color: #9fc9a8; }}
.cert.mid {{ background: #403a2a; color: #c9bd9f; }}
.certsum {{ color: #9ab; font-size: 13px; margin-top: -6px; }}
.header {{ display: flex; gap: 10px; align-items: center; margin-bottom: 8px; font-size: 12px; color: #999; }}
.badge {{ font-size: 11px; padding: 2px 8px; border-radius: 10px; font-weight: 700; }}
.badge.passed {{ background: #2e5d36; color: #c9f0d0; }}
.badge.dead {{ background: #5d2e2e; color: #f0c9c9; }}
.type {{ background: #2a3340; color: #9cf; border-radius: 10px; padding: 2px 8px; font-size: 11px; }}
.iid {{ margin-left: auto; word-break: break-all; }}
.row {{ display: flex; gap: 12px; align-items: flex-start; }}
.row img {{ width: 320px; border-radius: 6px; flex-shrink: 0; }}
.panels {{ display: flex; gap: 12px; flex: 1; min-width: 0; }}
.panel {{ flex: 1; background: #24272c; border-radius: 6px; padding: 10px; min-width: 0; }}
.panel h4 {{ margin: 0 0 6px; font-size: 11px; text-transform: uppercase; color: #888; }}
.stem {{ margin-bottom: 8px; font-size: 14px; }}
.opt {{ padding: 2px 8px; border-radius: 4px; font-size: 13px; }}
.opt.gold {{ background: #24432a; border: 1px solid #3a7d44; }}
.note {{ margin-top: 6px; color: #999; font-size: 12px; }}
details {{ margin-top: 10px; font-size: 13px; }}
summary {{ cursor: pointer; color: #9ab; }}
.round {{ margin: 8px 0; color: #c9a; }}
.round.clean {{ color: #7a9; }}
.round ul {{ margin: 4px 0 0 18px; color: #bbb; }}
</style></head>
<body>
<h1>Adversarial refinement — {passed} passed, {dead} dead, {discarded} discarded (hallucination), of {len(items)} items</h1>
{_certainty_summary(items)}
{''.join(sections)}
</body></html>"""

    out = Path(args.output_html)
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB, {len(items)} items, {passed} passed / {dead} dead)")


if __name__ == "__main__":
    main()
