"""Reproduce the RQ1 cross-body attribute-persistence audit.

Outputs:
  - RQ1 Attribute Audit.csv: one fully inspectable row per image and model.
  - RQ1 Attribute Audit.md: methods, calculations, and complete compact tables.
"""

from __future__ import annotations

import csv
import os
import re
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
COMBINED_CSV = HERE.parent / "dataset" / "All categories - combined.csv"
LEGACY_SOURCE = HERE.parent / "Curated Tournament Top 100"
CSV_OUT = HERE / "RQ1 Attribute Audit.csv"
MD_OUT = HERE / "RQ1 Attribute Audit.md"

BODY_FILES = {
    "W": LEGACY_SOURCE / "Wheelchair" / "Javier review wheelchair - organized.csv",
    "B": LEGACY_SOURCE / "Blind" / "Javier feedback blind - organized.csv",
    "P": LEGACY_SOURCE / "Pedestrian" / "Pedestrian benchmark - organized.csv",
}
BODY_NAMES = {"W": "wheelchair", "B": "blind", "P": "pedestrian"}
MODELS = ["1B", "8B", "35B", "120B"]

# The coding unit is an attribute family, not an individual word form.
ATTRIBUTE_PATTERNS = {
    "surface": r"\bcobbl\w*|\buneven\w*|\brough\w*|\bpav(?:ed|ing|ement)\b|\bgravel\w*|\bsurface\w*|\bslipper\w*|\bwet\b|\bstone\w*",
    "slope": r"\bslope\w*|\binclin\w*|\bgradient\w*|\buphill\b|\bdownhill\b|\bsteep\w*|\bascen\w*|\bdescen\w*",
    "steps": r"\bstair\w*|\bstep(?:s|ped|ping)?\b|\bdrop[- ]?off\w*|\blevel change\w*",
    "curb": r"\bcurb\w*|\bkerb\w*",
    "tracks/gaps": r"\btram\w*|\btrain\w*|\brail\w*|\btrack\w*|\bflangeway\w*|\bgap\w*",
    "crossing/markings": r"\bcrosswalk\w*|\bcrossing\w*|\bzebra\w*|\bpainted\w*|\byellow marking\w*|\broad marking\w*",
    "tactile/guidance": r"\btactile\w*|\bcane\w*|\bguidance\w*|\balign\w*|\bedge follow\w*|\bdetectab\w*",
    "traffic/roadway": r"\bvehicle\w*|\bcars?\b|\bbus(?:es)?\b|\btraffic\b|\broadway\b|\blanes?\b",
    "clearance/obstacle": r"\bnarrow\w*|\bwidth\b|\bclearance\b|\bbollards?\b|\bpoles?\b|\bstreet furniture\b|\bcontainers?\b|\bobstruct\w*|\bbarrier\w*",
    "signal": r"\bsignal\w*|\btraffic light\w*|\bacoustic\w*|\baudible\w*",
    "ramp": r"\bramps?\b",
}
IMPACT_PATTERN = re.compile(
    r"\bbarrier\w*|\bdifficult\w*|\bhazard\w*|\brisk\w*|\bobstacle\w*|"
    r"\bdemand\w*|\bchalleng\w*|\bunsafe\w*|\bblock\w*|\bproblem\w*|"
    r"\beffort\w*|\bimpass\w*|\bprevent\w*|\baffect\w*|\bconsequen\w*|"
    r"\bcritical\w*|\bdecisive\w*|\bmost\b",
    re.I,
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"\n+|(?<=[.!?])\s+", text) if part.strip()]


def supporting_observations(text: str) -> tuple[set[str], dict[str, list[str]]]:
    """Return attribute families in sentences that explicitly support a judgment."""
    observations: dict[str, list[str]] = defaultdict(list)
    for sentence in split_sentences(text):
        if not IMPACT_PATTERN.search(sentence):
            continue
        for attribute, pattern in ATTRIBUTE_PATTERNS.items():
            if re.search(pattern, sentence, re.I):
                observations[attribute].append(sentence)
    return set(observations), observations


def reference_core(package: str) -> str:
    """Keep the reference answer and, when present, its required checks."""
    match = re.search(
        r"(?:Revised )?Reference answer\s*\n+(.*?)(?=\n\n(?:Source row|Why the image|"
        r"Evaluation checklist|Required checks|Scene grounding|3\.|Uncertainty boundary))",
        package,
        re.S | re.I,
    )
    core = match.group(1) if match else package[:1200]
    checks = re.search(
        r"Required checks\s*\n+(.*?)(?=\n\n(?:Uncertainty boundary|Rubric adjustment|Final))",
        package,
        re.S | re.I,
    )
    if checks:
        core += "\n" + checks.group(1)
    return core


def reference_attributes(package: str) -> set[str]:
    core = reference_core(package)
    return {
        attribute
        for attribute, pattern in ATTRIBUTE_PATTERNS.items()
        if re.search(pattern, core, re.I)
    }


def join_set(values: set[str]) -> str:
    return "; ".join(sorted(values)) or "—"


def join_ids(rows: list[dict[str, str]]) -> str:
    return "; ".join(row["ID"] for row in rows)


def escape_md(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def load_body_rows() -> dict[str, list[dict[str, str]]]:
    if COMBINED_CSV.is_file():
        by_body: dict[str, list[dict[str, str]]] = {"W": [], "B": [], "P": []}
        for row in read_rows(COMBINED_CSV):
            prefix = (row.get("ID") or "").split("-", 1)[0].strip().upper()
            if prefix in by_body:
                by_body[prefix].append(row)
        return by_body
    return {body: read_rows(path) for body, path in BODY_FILES.items()}


data = load_body_rows()
grouped: dict[str, dict[str, list[dict[str, str]]]] = {
    body: defaultdict(list) for body in BODY_FILES
}
for body, rows in data.items():
    for row in rows:
        grouped[body][os.path.basename(row["Picture"])].append(row)

wp_images = sorted(set(grouped["W"]) & set(grouped["P"]))
three_body_images = set(wp_images) & set(grouped["B"])

audit_rows: list[dict[str, object]] = []
for model in MODELS:
    for image_name in wp_images:
        bodies = ["W", "P"] + (["B"] if image_name in three_body_images else [])
        reasoning_attrs: dict[str, set[str]] = {}
        answer_attrs: dict[str, set[str]] = {}
        refs: dict[str, set[str]] = {}
        observations: dict[str, dict[str, list[str]]] = {}
        for body in bodies:
            rows = grouped[body][image_name]
            reasoning_attrs[body] = set()
            answer_attrs[body] = set()
            refs[body] = set()
            observations[body] = defaultdict(list)
            for row in rows:
                attrs, obs = supporting_observations(row[f"Qwen3.5 {model} reasoning"])
                reasoning_attrs[body] |= attrs
                for attribute, sentences in obs.items():
                    observations[body][attribute].extend(sentences)
                answer_attrs[body] |= supporting_observations(
                    row[f"Qwen3.5 {model} answer"]
                )[0]
                package = row["Revised review package"] or row["Review package"]
                refs[body] |= reference_attributes(package)

        wp_common = reasoning_attrs["W"] & reasoning_attrs["P"]
        wp_carry = {
            attribute
            for attribute in wp_common
            if any(attribute not in refs[body] for body in ("W", "P"))
            and any(attribute in refs[body] for body in ("W", "P"))
        }
        triple_common: set[str] = set()
        triple_carry: set[str] = set()
        triple_answer_common: set[str] = set()
        if "B" in bodies:
            triple_common = reasoning_attrs["W"] & reasoning_attrs["B"] & reasoning_attrs["P"]
            triple_carry = {
                attribute
                for attribute in triple_common
                if any(attribute not in refs[body] for body in ("W", "B", "P"))
                and any(attribute in refs[body] for body in ("W", "B", "P"))
            }
            triple_answer_common = answer_attrs["W"] & answer_attrs["B"] & answer_attrs["P"]

        carry_details = []
        for attribute in sorted(triple_carry or wp_carry):
            scope = ("W", "B", "P") if triple_carry else ("W", "P")
            absent = [BODY_NAMES[body] for body in scope if attribute not in refs[body]]
            carry_details.append(f"{attribute} → absent from {', '.join(absent)} reference")

        row_out: dict[str, object] = {
            "model": model,
            "image": image_name,
            "three_body_available": int("B" in bodies),
            "wheelchair_ids": join_ids(grouped["W"][image_name]),
            "blind_ids": join_ids(grouped["B"][image_name]) if "B" in bodies else "",
            "pedestrian_ids": join_ids(grouped["P"][image_name]),
            "wheelchair_reasoning_attributes": join_set(reasoning_attrs["W"]),
            "blind_reasoning_attributes": join_set(reasoning_attrs.get("B", set())),
            "pedestrian_reasoning_attributes": join_set(reasoning_attrs["P"]),
            "wheelchair_reference_attributes": join_set(refs["W"]),
            "blind_reference_attributes": join_set(refs.get("B", set())),
            "pedestrian_reference_attributes": join_set(refs["P"]),
            "wp_common_attributes": join_set(wp_common),
            "wp_persistent": int(bool(wp_common)),
            "wp_carryover_attributes": join_set(wp_carry),
            "wp_body_irrelevant_carryover": int(bool(wp_carry)),
            "three_body_common_attributes": join_set(triple_common),
            "three_body_persistent": int(bool(triple_common)),
            "three_body_carryover_attributes": join_set(triple_carry),
            "three_body_body_irrelevant_carryover": int(bool(triple_carry)),
            "three_body_final_answer_common_attributes": join_set(triple_answer_common),
            "carryover_interpretation": "; ".join(carry_details) or "—",
        }
        for body in bodies:
            sentences = []
            for attribute in sorted(observations[body]):
                for sentence in observations[body][attribute]:
                    sentences.append(f"[{attribute}] {sentence}")
            row_out[f"{BODY_NAMES[body]}_supporting_sentences"] = " || ".join(dict.fromkeys(sentences))
        row_out.setdefault("blind_supporting_sentences", "")
        audit_rows.append(row_out)

fieldnames = list(audit_rows[0])
with CSV_OUT.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(audit_rows)


def count_rate(rows: list[dict[str, object]], field: str) -> tuple[int, int, float]:
    count = sum(int(row[field]) for row in rows)
    total = len(rows)
    return count, total, 100 * count / total


aggregate = []
family_counts: dict[str, Counter[str]] = {}
answer_common = []
for model in MODELS:
    model_rows = [row for row in audit_rows if row["model"] == model]
    triple_rows = [row for row in model_rows if row["three_body_available"]]
    wp_p = count_rate(model_rows, "wp_persistent")
    wp_c = count_rate(model_rows, "wp_body_irrelevant_carryover")
    tb_p = count_rate(triple_rows, "three_body_persistent")
    tb_c = count_rate(triple_rows, "three_body_body_irrelevant_carryover")
    aggregate.append((model, wp_p, wp_c, tb_p, tb_c))
    counts = Counter()
    final_count = 0
    for row in triple_rows:
        if row["three_body_final_answer_common_attributes"] != "—":
            final_count += 1
        if row["three_body_carryover_attributes"] != "—":
            counts.update(str(row["three_body_carryover_attributes"]).split("; "))
    family_counts[model] = counts
    answer_common.append((model, final_count, len(triple_rows), 100 * final_count / len(triple_rows)))

md: list[str] = []
md += [
    "# Appendix A — Full RQ1 attribute-persistence audit",
    "",
    "This appendix reproduces every value in Figure 1 and exposes every image-level coding decision for human inspection.",
    "",
    f"The machine-readable audit contains {len(audit_rows)} model–image observations: [RQ1 Attribute Audit.csv](RQ1%20Attribute%20Audit.csv). The CSV also contains the complete supporting sentences that triggered each attribute code.",
    "",
    "## A.1 Coding and calculation rules",
    "",
    "1. The script groups rows by source-image basename and body.",
    "2. The script splits each reasoning trace into sentences.",
    "3. The script retains only sentences that connect a feature to difficulty, effort, risk, safety, blockage, route completion, or another judgment consequence.",
    "4. The script codes the retained sentences into the eleven attribute families below.",
    "5. The script marks cross-body persistence when the compared bodies share at least one coded attribute.",
    "6. The script marks body-irrelevant carryover when a shared attribute appears in at least one compared body's reference answer or required checks but is absent from at least one other body's reference evidence.",
    "7. The script calculates each plotted percentage as `flagged scenes / eligible shared scenes × 100`.",
    "",
    "The reference extraction uses the revised reference answer and required checks when available. Otherwise, it uses the original reference answer. The method treats the review package as the operational definition of relevance; it does not claim that package omissions establish universal real-world irrelevance.",
    "",
    "| Attribute family | Case-insensitive lexical patterns |",
    "|---|---|",
]
for attribute, pattern in ATTRIBUTE_PATTERNS.items():
    md.append(f"| {attribute} | `{escape_md(pattern)}` |")

md += [
    "",
    "## A.2 Figure 1 calculations",
    "",
    "| Model | Exact W–P persistent | Calculation | Exact W–P carryover | Calculation | Three-body persistent | Calculation | Three-body carryover | Calculation |",
    "|---:|---:|---|---:|---|---:|---|---:|---|",
]
for model, wp_p, wp_c, tb_p, tb_c in aggregate:
    md.append(
        f"| {model} | {wp_p[2]:.1f}% | {wp_p[0]}/{wp_p[1]} × 100 | "
        f"{wp_c[2]:.1f}% | {wp_c[0]}/{wp_c[1]} × 100 | "
        f"{tb_p[2]:.1f}% | {tb_p[0]}/{tb_p[1]} × 100 | "
        f"{tb_c[2]:.1f}% | {tb_c[0]}/{tb_c[1]} × 100 |"
    )

md += [
    "",
    "## A.3 Body-irrelevant carryover by attribute family",
    "",
    "The counts below are numbers of three-body scenes. One scene can contribute to several families.",
    "",
    "| Model | " + " | ".join(ATTRIBUTE_PATTERNS) + " |",
    "|---:|" + "---:|" * len(ATTRIBUTE_PATTERNS),
]
for model in MODELS:
    md.append("| " + model + " | " + " | ".join(str(family_counts[model][a]) for a in ATTRIBUTE_PATTERNS) + " |")

md += [
    "",
    "## A.4 Attribute persistence in final answers",
    "",
    "| Model | Three-body scenes with a common answer attribute | Calculation |",
    "|---:|---:|---|",
]
for model, count, total, rate in answer_common:
    md.append(f"| {model} | {rate:.1f}% | {count}/{total} × 100 |")

md += [
    "",
    "## A.5 Complete image-level audit",
    "",
    "Each table includes all 77 exact wheelchair–pedestrian scenes. Rows with blind IDs also belong to the 71-scene three-body extension. `1` means that the image meets the stated criterion. The linked CSV provides the full supporting sentences for each cell.",
]
for model in MODELS:
    md += [
        "",
        f"### A.5.{MODELS.index(model)+1} {model}",
        "",
        "| Image | W IDs | B IDs | P IDs | W reasoning attributes | B reasoning attributes | P reasoning attributes | W reference attributes | B reference attributes | P reference attributes | W–P common | W–P carryover | All-three common | All-three carryover | Carryover interpretation |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in [r for r in audit_rows if r["model"] == model]:
        values = [
            row["image"], row["wheelchair_ids"], row["blind_ids"] or "—", row["pedestrian_ids"],
            row["wheelchair_reasoning_attributes"], row["blind_reasoning_attributes"], row["pedestrian_reasoning_attributes"],
            row["wheelchair_reference_attributes"], row["blind_reference_attributes"], row["pedestrian_reference_attributes"],
            row["wp_common_attributes"], row["wp_carryover_attributes"], row["three_body_common_attributes"],
            row["three_body_carryover_attributes"], row["carryover_interpretation"],
        ]
        md.append("| " + " | ".join(escape_md(str(value)) for value in values) + " |")

MD_OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"Wrote {CSV_OUT}")
print(f"Wrote {MD_OUT}")
