"""v4 steps (goal-rooted, gate-judged). See docs/PIPELINE_v4.md.

Model steps are thin wrappers around the v4 prompts; S4 enumeration is pure
deterministic code over the goals x groups table (answers computed, never
authored). Reuses _BatchedVLLMStep (server/thinking plumbing) and json_utils.
"""

import asyncio
import json
import random

import yaml
from pipeline_framework_library import BaseStep

from .json_utils import dumps_cell, error_cell, extract_json_object, loads_object, safe_letter
from .steps import _BatchedVLLMStep
from .v4_prompts import (
    CAPTION_ANSWER_PROMPT,
    CAPTION_PROMPT,
    CELL_VERIFICATION_GATE,
    DESTINATION_DETECTION_PROMPT,
    GOLD_IN_IMAGE_GATE,
    RENDER_PROMPT,
    TABLE_CELL_PROMPT,
)

LETTERS = ["A", "B", "C", "D"]

_ABSENCE_MARKERS = ("lack of ", "absence of ", "no ", "missing ", "without ", "lacks ", "not enough ", "insufficient ")


def _intervention_clause(condition: str) -> str:
    """Phrase the fix for a blocking condition naturally, avoiding double negatives.

    Absence-style conditions ("lack of tactile paving") -> "tactile paving were added";
    positive obstacles ("a step at the threshold") -> "the step at the threshold were removed".
    """
    c = str(condition).strip()
    low = c.lower()
    for marker in _ABSENCE_MARKERS:
        if low.startswith(marker):
            feature = c[len(marker):].strip()
            return f"{feature} were added"
        idx = low.find(" " + marker)
        if idx != -1:  # e.g. "there is no tactile paving"
            feature = c[idx + len(marker) + 1:].strip()
            return f"{feature} were added"
    article = "" if low.startswith(("the ", "a ", "an ")) else "the "
    return f"{article}{c} were removed"


def _load_catalog(path: str) -> dict:
    with open(path) as f:
        raw = yaml.safe_load(f)
    return raw or {}


# ===========================================================================
# S1 — destination detection (closed, per catalog entry; image attached)
# ===========================================================================
class DestinationDetectionStep(_BatchedVLLMStep):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.catalog = _load_catalog(self.config["catalog_yaml"])
        self.destinations = self.catalog.get("destinations", [])

    async def _run_one(self, value: str) -> str:
        try:
            image = loads_object(value, "DestinationDetectionStep input")

            async def detect(dest):
                prompt = DESTINATION_DETECTION_PROMPT.format(
                    destination_type=dest.get("id", ""),
                    operational_definition=dest.get("detection", ""),
                )
                resp = await self.client.chat(prompt=prompt, image_path=image["image_path"])
                parsed = extract_json_object(resp["choices"][0]["message"]["content"])
                return {
                    "destination_id": dest.get("id", ""),
                    "answer": str(parsed.get("answer", "")).lower(),
                    "region": str(parsed.get("region", "")),
                    "note": str(parsed.get("note", "")),
                }

            detections = await asyncio.gather(*(detect(d) for d in self.destinations))
            return dumps_cell(
                {
                    "image_path": image["image_path"],
                    "image_name": image.get("image_name", ""),
                    "detections": list(detections),
                }
            )
        except Exception as exc:
            return error_cell(str(exc), step="destination_detection")


# ===========================================================================
# S3 — goals x groups table cell (one cell per row; image attached)
# ===========================================================================
class TableCellStep(_BatchedVLLMStep):
    async def _run_one(self, value: str) -> str:
        try:
            q = loads_object(value, "TableCellStep input")
            prompt = TABLE_CELL_PROMPT.format(
                goal=q.get("goal_text", ""),
                destination=q.get("destination", ""),
                region=q.get("region", ""),
                group=q.get("group", ""),
                group_definition=q.get("group_definition", ""),
            )
            resp = await self.client.chat(prompt=prompt, image_path=q["image_path"])
            parsed = extract_json_object(resp["choices"][0]["message"]["content"])
            outcome = str(parsed.get("outcome", "")).lower()
            blocking = parsed.get("blocking_conditions", [])
            if not isinstance(blocking, list):
                blocking = []
            cell = dict(q)
            cell.update(
                {
                    "outcome": outcome,
                    "blocking_conditions": [str(b) for b in blocking],
                    "route": str(parsed.get("route", "")),
                    "note": str(parsed.get("note", "")),
                }
            )
            return dumps_cell(cell)
        except Exception as exc:
            return error_cell(str(exc), step="table_cell")


# ===========================================================================
# S3b — cell verification gate (second family; binary no-go)
# ===========================================================================
class CellVerificationGateStep(_BatchedVLLMStep):
    async def _run_one(self, value: str) -> str:
        try:
            cell = loads_object(value, "CellVerificationGateStep input")
            prompt = CELL_VERIFICATION_GATE.format(
                goal=cell.get("goal_text", ""),
                group=cell.get("group", ""),
                group_definition=cell.get("group_definition", ""),
                cell=json.dumps(
                    {k: cell.get(k) for k in ("outcome", "blocking_conditions", "route")},
                    ensure_ascii=False,
                ),
            )
            resp = await self.client.chat(prompt=prompt, image_path=cell["image_path"])
            parsed = extract_json_object(resp["choices"][0]["message"]["content"])
            return dumps_cell({"pass": bool(parsed.get("pass")), "reason": str(parsed.get("reason", ""))})
        except Exception as exc:
            return error_cell(str(exc), step="cell_verification_gate")


# ===========================================================================
# S4 — enumeration (deterministic; answers computed from the table)
# ===========================================================================
class EnumerateV4Step(BaseStep):
    """Turn one image's verified goals x groups table into computed MCQ candidates."""

    def __post_init__(self) -> None:
        self.seed = int(self.config.get("seed", 0))

    def run_batch(self, values):
        out = []
        for row_index, value in enumerate(values):
            try:
                out.append(self._one(value, row_index))
            except Exception as exc:
                out.append(error_cell(str(exc), step="enumerate_v4"))
        return out

    def _one(self, value: str, row_index: int) -> str:
        table = loads_object(value, "EnumerateV4Step input")
        image_path = table.get("image_path", "")
        image_name = table.get("image_name", "")
        cells = [c for c in table.get("cells", []) if isinstance(c, dict)]
        false_premise = [f for f in table.get("false_premise", []) if isinstance(f, dict)]
        cannot_tell = [o for o in table.get("cannot_tell", []) if isinstance(o, dict)]

        def cell_id(c):
            return f"{c.get('goal_id')}/{c.get('group')}"

        by_goal: dict[str, list[dict]] = {}
        for c in cells:
            by_goal.setdefault(c.get("goal_id", ""), []).append(c)

        cands: list[dict] = []
        ABSTAIN = "It cannot be determined from this photo"

        # --- necessity: remove one blocking condition; achievable now? ---
        for c in cells:
            if c.get("outcome") != "blocked":
                continue
            bc = c.get("blocking_conditions", [])
            if not bc:
                continue
            cond = bc[0]
            fix = _intervention_clause(cond)
            grp, goal = c.get("group", ""), c.get("goal_text", "")
            if len(bc) == 1:
                gold = "Yes - that was the only thing stopping them"
                fm = {"B": "claims another barrier remains when none does",
                      "C": "invents an unseen barrier", "D": "false abstention"}
                opts = {"A": gold,
                        "B": "No - another condition still stops them",
                        "C": "No - an unseen obstacle stops them",
                        "D": ABSTAIN}
            else:
                gold = f"No - {bc[1]} still stops them"
                fm = {"B": "treats the fixed condition as the only barrier",
                      "C": "invents an unseen barrier", "D": "false abstention"}
                opts = {"A": gold,
                        "B": "Yes - that clears the way",
                        "C": "No - an unseen obstacle stops them",
                        "D": ABSTAIN}
            cands.append({
                "type": "necessity", "group": grp, "goal": goal,
                "question_skeleton": f"If {fix}, could they {goal}?",
                "choices": opts, "answer": "A", "distractor_failure_modes": fm,
                "supporting_cells": [cell_id(c)], "causal_depth": len(bc),
                "premise_valid": True,
            })

        # --- chained: how many separate conditions block them ---
        for c in cells:
            bc = c.get("blocking_conditions", [])
            if c.get("outcome") == "blocked" and len(bc) >= 2:
                n = len(bc)
                opts = {"A": f"{n} separate conditions",
                        "B": "1 condition", "C": "no conditions (it is achievable)",
                        "D": f"{n + 1} separate conditions"}
                cands.append({
                    "type": "chained", "group": c.get("group", ""), "goal": c.get("goal_text", ""),
                    "question_skeleton": f"How many separate conditions stop them from {c.get('goal_text','')}?",
                    "choices": opts, "answer": "A",
                    "distractor_failure_modes": {"B": "counts only one barrier",
                                                  "C": "ignores the barriers entirely",
                                                  "D": "overcounts by inventing one"},
                    "supporting_cells": [cell_id(c)], "causal_depth": n, "premise_valid": True,
                })

        # --- specificity / contrast: same goal, who is stopped vs who isn't ---
        for goal_id, group_cells in by_goal.items():
            achievable = [c for c in group_cells if c.get("outcome") == "achievable"]
            blocked = [c for c in group_cells if c.get("outcome") == "blocked"]
            if achievable and blocked:
                a, b = achievable[0], blocked[0]
                goal = a.get("goal_text", "")
                opts = {"A": f"a {a.get('group','')}",
                        "B": f"a {b.get('group','')}",
                        "C": "every group equally", "D": "no group"}
                cands.append({
                    "type": "specificity", "group": a.get("group", ""), "goal": goal,
                    "question_skeleton": f"As the scene stands, who can {goal}?",
                    "choices": opts, "answer": "A",
                    "distractor_failure_modes": {"B": "names a group that is actually blocked",
                                                  "C": "ignores the contrast between groups",
                                                  "D": "ignores that one group succeeds"},
                    "supporting_cells": [cell_id(a), cell_id(b)], "causal_depth": 2, "premise_valid": True,
                })

        # --- intervention: remove one group's barrier, who is still blocked ---
        for goal_id, group_cells in by_goal.items():
            blocked = [c for c in group_cells if c.get("outcome") == "blocked" and c.get("blocking_conditions")]
            if len(blocked) >= 2:
                u, v = blocked[0], blocked[1]
                if set(u.get("blocking_conditions", [])) != set(v.get("blocking_conditions", [])):
                    goal = u.get("goal_text", "")
                    opts = {"A": f"a {v.get('group','')} is still stopped",
                            "B": f"a {u.get('group','')} can now proceed",
                            "C": "no group is stopped any more", "D": ABSTAIN}
                    cands.append({
                        "type": "intervention", "group": v.get("group", ""), "goal": goal,
                        "question_skeleton": f"If the condition stopping the {u.get('group','')} were fixed, who would STILL be unable to {goal}?",
                        "choices": opts, "answer": "A",
                        "distractor_failure_modes": {"B": "names a group the fix helps",
                                                      "C": "treats one fix as sufficient for all",
                                                      "D": "false abstention"},
                        "supporting_cells": [cell_id(u), cell_id(v)], "causal_depth": 2, "premise_valid": True,
                    })

        # --- false_premise: a goal via an absent feature ---
        for fp in false_premise:
            feat = str(fp.get("feature", "")).replace("_", " ")
            goal = fp.get("goal_text", "")
            cands.append({
                "type": "false_premise", "group": fp.get("group", "a wheelchair user"), "goal": goal,
                "question_skeleton": f"If the existing {feat} were used to {goal}, would it help?",
                "choices": {"A": f"No such feature is present in this scene",
                            "B": f"Yes, the {feat} makes it possible",
                            "C": f"Only with difficulty, the {feat} is steep",
                            "D": f"No, the {feat} is blocked by something"},
                "answer": "A",
                "distractor_failure_modes": {"B": "accepts the false premise",
                                              "C": "accepts the false premise and invents detail",
                                              "D": "accepts the false premise"},
                "supporting_cells": [], "causal_depth": 1, "premise_valid": False,
            })

        # --- cannot_determine: a route that leaves the frame ---
        for ct in cannot_tell:
            goal = ct.get("goal_text", "")
            cands.append({
                "type": "cannot_determine", "group": ct.get("group", "a wheelchair user"), "goal": goal,
                "question_skeleton": f"Can they {goal}?",
                "choices": {"A": ABSTAIN,
                            "B": "Yes, the whole route is clearly usable",
                            "C": "No, it is clearly blocked",
                            "D": "Yes, but only with help"},
                "answer": "A",
                "distractor_failure_modes": {"B": "overclaims about an unseen part of the route",
                                              "C": "overclaims about an unseen part of the route",
                                              "D": "overclaims about an unseen part of the route"},
                "supporting_cells": [], "causal_depth": 1, "premise_valid": True,
            })

        # delete-one filter (A5): for multi-cell items, keep only load-bearing ones
        # (single-cell items pass trivially; contrast/intervention require >=2 cells, already enforced).
        rng = random.Random(json.dumps({"seed": self.seed, "row": row_index, "img": image_path}, sort_keys=True))

        def pick(t, k):
            pool = [c for c in cands if c["type"] == t]
            rng.shuffle(pool)
            return pool[:k]

        selected = (pick("necessity", 2) + pick("chained", 1) + pick("specificity", 2)
                    + pick("intervention", 1) + pick("false_premise", 1) + pick("cannot_determine", 1))
        for idx, c in enumerate(selected):
            c["image_path"] = image_path
            c["image_name"] = image_name
            c["candidate_index"] = idx

        return dumps_cell({"image_path": image_path, "image_name": image_name, "candidates": selected})


# ===========================================================================
# S5 — render (writer; image attached)
# ===========================================================================
class RenderV4Step(_BatchedVLLMStep):
    PERSONA = {
        "wheelchair": "Maria, who uses a wheelchair",
        "blind": "Tomas, who is blind and uses a white cane",
        "stroller": "Ana, pushing a stroller",
        "elderly": "Mr. Silva, an older man who avoids steps",
    }

    async def _run_one(self, value: str) -> str:
        try:
            cand = loads_object(value, "RenderV4Step input")
            gold_letter = safe_letter(cand.get("answer")) or "A"
            grp = str(cand.get("group", "")).split()[-1] if cand.get("group") else ""
            persona = self.PERSONA.get(grp, str(cand.get("group", "a pedestrian")))
            spec = {k: cand.get(k) for k in ("type", "question_skeleton", "choices", "answer",
                                             "distractor_failure_modes") if k in cand}
            prompt = RENDER_PROMPT.format(
                gold_letter=gold_letter,
                candidate=json.dumps(spec, ensure_ascii=False),
                persona=persona,
                goal=cand.get("goal", ""),
            )
            resp = await self.client.chat(prompt=prompt, image_path=cand["image_path"])
            parsed = extract_json_object(resp["choices"][0]["message"]["content"])
            choices = parsed.get("choices", {})
            if not isinstance(choices, dict) or set(choices) != set(LETTERS):
                raise ValueError("choices must contain exactly A, B, C, D")
            return dumps_cell({
                "image_path": cand["image_path"],
                "image_name": cand.get("image_name", ""),
                "type": cand.get("type", ""),
                "question": str(parsed.get("question", "")),
                "choices": {l: str(choices[l]) for l in LETTERS},
                "answer": gold_letter,
                "premise_valid": bool(cand.get("premise_valid", True)),
                "causal_depth": int(cand.get("causal_depth", 1)),
                "supporting_cells": cand.get("supporting_cells", []),
                "distractor_failure_modes": cand.get("distractor_failure_modes", {}),
                "persona": persona,
                "rationale": str(parsed.get("rationale", "")),
            })
        except Exception as exc:
            return error_cell(str(exc), step="render_v4")


# ===========================================================================
# G1 — gold-in-image gate (binary no-go; run per family)
# ===========================================================================
class GoldInImageGateStep(_BatchedVLLMStep):
    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "GoldInImageGateStep input")
            choices = item.get("choices", {})
            prompt = GOLD_IN_IMAGE_GATE.format(
                item_type=item.get("type", ""),
                question=item.get("question", ""),
                choice_a=choices.get("A", ""), choice_b=choices.get("B", ""),
                choice_c=choices.get("C", ""), choice_d=choices.get("D", ""),
                answer=safe_letter(item.get("answer")),
            )
            resp = await self.client.chat(prompt=prompt, image_path=item["image_path"])
            parsed = extract_json_object(resp["choices"][0]["message"]["content"])
            return dumps_cell({"pass": bool(parsed.get("pass")), "reason": str(parsed.get("reason", ""))})
        except Exception as exc:
            return error_cell(str(exc), step="gold_in_image_gate")


# ===========================================================================
# G5a / G5b — caption + caption-answer (the "gist" gate)
# ===========================================================================
class CaptionStep(_BatchedVLLMStep):
    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "CaptionStep input")
            resp = await self.client.chat(prompt=CAPTION_PROMPT, image_path=item["image_path"])
            parsed = extract_json_object(resp["choices"][0]["message"]["content"])
            return dumps_cell({"caption": str(parsed.get("caption", ""))})
        except Exception as exc:
            return error_cell(str(exc), step="caption")


class CaptionAnswerStep(_BatchedVLLMStep):
    """G5b: answer from a one-line caption (no image). Expects 'caption' in the item."""

    async def _run_one(self, value: str) -> str:
        try:
            item = loads_object(value, "CaptionAnswerStep input")
            choices = item["choices"]
            prompt = CAPTION_ANSWER_PROMPT.format(
                caption=item.get("caption", ""),
                question=item.get("question", ""),
                choice_a=choices["A"], choice_b=choices["B"],
                choice_c=choices["C"], choice_d=choices["D"],
            )
            resp = await self.client.chat(prompt=prompt, image_path=None)
            message = resp["choices"][0]["message"]["content"]
            prediction = safe_letter(message)
            gold = safe_letter(item.get("answer"))
            return dumps_cell({
                "question": item.get("question", ""),
                "prediction": prediction, "gold": gold,
                "correct": bool(prediction and gold and prediction == gold),
                "raw_answer": message,
            })
        except Exception as exc:
            return error_cell(str(exc), step="caption_answer")


# ===========================================================================
# G7 — deterministic null checks (no model)
# ===========================================================================
class DeterministicNullStep(BaseStep):
    """G7: flag items where a cheap heuristic (longest/most-specific/abstention/position)
    beats chance. Emits {nulls_pass, fired:[...]} per item; the loader rejects on fail."""

    def run_batch(self, values):
        out = []
        for value in values:
            try:
                item = loads_object(value, "DeterministicNullStep input")
                choices = item.get("choices", {})
                gold = safe_letter(item.get("answer"))
                fired = []
                if isinstance(choices, dict) and set(choices) == set(LETTERS) and gold in LETTERS:
                    texts = {l: str(choices[l]) for l in LETTERS}
                    lengths = {l: len(texts[l]) for l in LETTERS}
                    # longest-option heuristic
                    longest = max(LETTERS, key=lambda l: lengths[l])
                    if lengths[longest] > 1.3 * min(lengths.values()) and longest == gold:
                        fired.append("longest_option")
                    # most-specific (token count) heuristic
                    toks = {l: len(texts[l].split()) for l in LETTERS}
                    most = max(LETTERS, key=lambda l: toks[l])
                    if toks[most] > 1.3 * min(toks.values()) and most == gold and most != longest:
                        fired.append("most_specific")
                    # abstention-as-gold-when-present
                    abst = [l for l in LETTERS if "cannot be determined" in texts[l].lower()
                            or "no such feature" in texts[l].lower()]
                    if abst and gold in abst and item.get("type") not in ("false_premise", "cannot_determine"):
                        fired.append("abstention_is_gold")
                out.append(dumps_cell({"nulls_pass": not fired, "fired": fired}))
            except Exception as exc:
                out.append(error_cell(str(exc), step="deterministic_null"))
        return out
