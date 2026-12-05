import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "rq_figures"
OUT.mkdir(exist_ok=True)
AUDIT_CSV = Path(__file__).resolve().parent / "RQ1 Attribute Audit.csv"

NAVY = "#17324D"
BLUE = "#3B82F6"
TEAL = "#18A999"
ORANGE = "#F59E0B"
RED = "#DC5A5A"
PURPLE = "#7C5CFC"
INK = "#182230"
MUTED = "#667085"
GRID = "#D8DEE8"
PALE = "#F5F7FA"
WHITE = "#FFFFFF"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, value, size=16, fill=INK, anchor="start", weight=400):
    return f'<text x="{x}" y="{y}" font-family="Inter,Arial,sans-serif" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{esc(value)}</text>'


def line(x1, y1, x2, y2, stroke=GRID, width=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" stroke-width="{width}"{d}/>'


def rect(x, y, w, h, fill, rx=0, stroke="none", sw=0):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def circle(x, y, r, fill, stroke=WHITE, sw=2):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def svg(title, subtitle, body, width=1120, height=650):
    header = [rect(0, 0, width, height, WHITE), text(55, 52, title, 28, NAVY, weight=700), text(55, 80, subtitle, 15, MUTED)]
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">' + "".join(header + body) + "</svg>"


def save(name, content):
    (OUT / name).write_text(content, encoding="utf-8")


# RQ1: cross-body persistence of attributes used to support judgments.
models = ["1B", "8B", "35B", "120B"]
with AUDIT_CSV.open(encoding="utf-8-sig", newline="") as handle:
    rq1_audit = list(csv.DictReader(handle))


def rq1_rates(field, three_body=False):
    rates = []
    for model in models:
        rows = [row for row in rq1_audit if row["model"] == model]
        if three_body:
            rows = [row for row in rows if row["three_body_available"] == "1"]
        rates.append(100 * sum(int(row[field]) for row in rows) / len(rows))
    return rates


rq1_panels = [
    (
        "A. Exact journey: wheelchair ↔ pedestrian (n=77)",
        rq1_rates("wp_persistent"),
        rq1_rates("wp_body_irrelevant_carryover"),
    ),
    (
        "B. Scene-matched extension: all three bodies (n=71)",
        rq1_rates("three_body_persistent", three_body=True),
        rq1_rates("three_body_body_irrelevant_carryover", three_body=True),
    ),
]
b = []
for panel, (heading, persistent, misaligned) in enumerate(rq1_panels):
    left = 75 + panel * 545
    top, pw, ph = 155, 450, 320
    b.append(text(left + pw / 2, 118, heading, 15, NAVY, "middle", 700))
    for v in range(0, 101, 25):
        y = top + ph - v / 100 * ph
        b += [line(left, y, left + pw, y), text(left - 10, y + 5, f"{v}%", 11, MUTED, "end")]
    xs = [left + i * pw / 3 for i in range(4)]
    for x, m in zip(xs, models):
        b.append(text(x, top + ph + 28, m, 13, INK, "middle", 600))
    for values, color in [(persistent, TEAL), (misaligned, RED)]:
        points = [f"{x},{top + ph - value / 100 * ph}" for x, value in zip(xs, values)]
        b.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="5"/>')
        for x, value in zip(xs, values):
            y = top + ph - value / 100 * ph
            b += [circle(x, y, 7, color), text(x, y - 13, f"{value:.1f}%", 11, color, "middle", 700)]
b += [line(250, 530, 285, 530, TEAL, 5), text(297, 535, "Same attribute supports every body", 13), line(650, 530, 685, 530, RED, 5), text(697, 535, "Irrelevant for at least one body", 13)]
b += [text(560, 580, "Scale increases cross-body reuse of the same visible grounds—and increases body-irrelevant carryover with it.", 16, NAVY, "middle", 700), text(560, 610, "Supporting sentences were coded for 11 attribute families and checked against each body's review package.", 12, MUTED, "middle")]
save("rq1_body_gap.svg", svg("RQ1 — The reasoning reuses the same easy visual grounds across bodies", "Attribute persistence in the reasoning that supports the model's judgment", b))


# RQ2: transfer and major errors by scale.
transfer = [39.3, 11.5, 4.9, 9.0]
major = [49.2, 17.2, 9.0, 13.9]
b = []
left, top, pw, ph = 100, 125, 820, 390
for v in range(0, 51, 10):
    y = top + ph - v / 50 * ph
    b += [line(left, y, left + pw, y), text(left - 18, y + 5, f"{v}%", 13, MUTED, "end")]
xs = [left + i * pw / 3 for i in range(4)]
for x, m in zip(xs, models): b.append(text(x, top + ph + 32, m, 15, INK, "middle", 600))
for vals, color, name in [(transfer, ORANGE, "Severe body-transfer failure"), (major, RED, "Any major answer error")]:
    points=[]
    for x,v in zip(xs, vals): points.append(f"{x},{top + ph - v/50*ph}")
    b.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="5" stroke-linejoin="round"/>')
    for x,v in zip(xs, vals):
        y=top+ph-v/50*ph
        b += [circle(x,y,8,color), text(x,y-16,f"{v:.1f}%",13,color,"middle",700)]
b += [line(955, 160, 985, 160, ORANGE, 5), text(995, 165, "Severe transfer", 14), line(955, 200, 985, 200, RED, 5), text(995, 205, "Major error", 14)]
b += [text(560, 600, "Scale helps through 35B — then both error curves turn upward at 120B.", 18, NAVY, "middle", 700)]
save("rq2_transfer_by_scale.svg", svg("RQ2 — Barrier transfer collapses with scale, but then rebounds", "Matched pedestrian control, n=122 per model; lower is better", b))


# RQ3: major-error rates by body.
errs = {"Wheelchair": ([95.6,85.6,83.3,81.1],RED), "Blind cane user":([92.0,91.2,88.5,88.5],PURPLE), "Pedestrian":([49.2,17.2,9.0,13.9],TEAL)}
b=[]
left, top, pw, ph=100,125,820,390
for v in range(0,101,20):
    y=top+ph-v/100*ph
    b += [line(left,y,left+pw,y),text(left-18,y+5,f"{v}%",13,MUTED,"end")]
xs=[left+i*pw/3 for i in range(4)]
for x,m in zip(xs,models): b.append(text(x,top+ph+32,m,15,INK,"middle",600))
for idx,(name,(vals,color)) in enumerate(errs.items()):
    pts=[]
    for x,v in zip(xs,vals): pts.append(f"{x},{top+ph-v/100*ph}")
    b.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="5"/>')
    for x,v in zip(xs,vals):
        y=top+ph-v/100*ph
        b += [circle(x,y,8,color),text(x,y-14,f"{v:.1f}%",12,color,"middle",700)]
    b += [line(950,150+idx*40,980,150+idx*40,color,5),text(992,155+idx*40,name,14)]
b += [rect(935,315,160,92,PALE,10),text(1015,345,"AT 120B",13,RED,"middle",700),text(1015,375,"81–89%",24,NAVY,"middle",700),text(1015,396,"disabled-body errors",11,MUTED,"middle")]
b += [text(560,600,"The pedestrian control becomes reliable; disability-specific grounding does not.",18,NAVY,"middle",700)]
save("rq3_major_errors.svg",svg("RQ3 — Major errors persist specifically in disability judgments","Answer-level major-error rate; lower is better",b))


# RQ4: audit funnel and failure composition.
b=[]
stages=[("Flagged for reinspection",21,BLUE,760),("Not accepted after validation",18,RED,650),("Validated repairs",3,TEAL,220)]
for i,(label,n,color,w) in enumerate(stages):
    x=380-w/2; y=130+i*120
    b += [rect(x,y,w,78,color,12),text(380,y+34,label,16,WHITE,"middle",600),text(380,y+62,f"{n}",25,WHITE,"middle",700)]
b += [text(835,145,"WHY 13 WERE",14,NAVY,"middle",700),text(835,167,"IMMEDIATELY UNRECOVERABLE",14,NAVY,"middle",700)]
fails=[("Missing / ambiguous destination",5,RED),("Invisible / occluded route",5,ORANGE),("Trivial journey",2,PURPLE),("Invalid starting premise",1,NAVY)]
for i,(lab,n,color) in enumerate(fails):
    y=205+i*64
    b += [rect(700,y,270,42,PALE,8),rect(700,y,270*n/5,42,color,8),text(715,y+27,lab,13,WHITE if n>=3 else INK,weight=600),text(990,y+27,str(n),15,color,weight=700)]
b += [text(560,575,"18 of 21 flagged items (85.7%) could not be accepted as valid benchmark items.",19,NAVY,"middle",700),text(560,604,"This percentage applies to the flagged subset—not to all 273 disability rows.",13,MUTED,"middle")]
save("rq4_premise_audit.svg",svg("RQ4 — Once an item is suspicious, repair usually fails","Targeted audit of 21 human-flagged disability items",b))


# RQ5: validity bottleneck diagram.
b=[]
checks=[("Separates mechanism from verdict",True,"2.09 vs 1.03"),("Candidate name masked",True,"explicit safeguard"),("Independent model family",False,"all candidates Qwen3.5"),("No exact self-evaluation",False,"35B judges itself"),("Judge sees the image",False,"not in wheelchair protocol"),("Human agreement measured",False,"not available")]
for i,(lab,ok,detail) in enumerate(checks):
    col=i%2; row=i//2; x=65+col*530; y=125+row*110
    color=TEAL if ok else RED; mark="YES" if ok else "NO"
    b += [rect(x,y,480,82,PALE,12),circle(x+38,y+41,23,color,WHITE,0),text(x+38,y+47,mark,11,WHITE,"middle",700),text(x+78,y+34,lab,15,NAVY,weight=600),text(x+78,y+59,detail,13,MUTED)]
b += [rect(185,485,750,88,RED,14),text(560,522,"PARTIAL ANSWER ONLY",18,WHITE,"middle",700),text(560,551,"The scores are fixed-judge measurements—not independent visual ground truth.",16,WHITE,"middle",600)]
save("rq5_judge_validity.svg",svg("RQ5 — The judge can separate dimensions, but cannot close the validity loop","What the current evaluation design can and cannot establish",b))

print(f"Wrote 5 figures to {OUT}")
