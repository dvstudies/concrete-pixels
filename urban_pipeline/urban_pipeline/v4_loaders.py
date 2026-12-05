"""v4 loaders. The S4 enumeration reuses v3's CounterfactualCandidateLoader
(same {candidates:[...]} cell shape); assembly reuses v3's Marginal/Contrastive
loaders. New here: catalog-driven goal expansion (S2) and table assembly (S3->S4).
"""

import json
from pathlib import Path

import pandas as pd
import yaml
from pipeline_framework_library import BaseDataLoader

from .json_utils import dumps_cell


def _load_catalog(path: str) -> dict:
    with open(Path(path).expanduser()) as f:
        return yaml.safe_load(f) or {}


class GoalExpansionLoader(BaseDataLoader):
    """S2: detections -> one (goal, group) cell-query per row, via the catalog.

    Also derives per-image false-premise material (expected features of verified
    destinations) carried on every cell row for later table reassembly.
    """

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "detections_json")
        self.output_column = self.config.get("output_column", "cell_query")
        self.catalog = _load_catalog(self.config["catalog_yaml"])
        self.group_def = {g["id"]: g.get("definition", "") for g in self.catalog.get("groups", [])}
        self.dest_by_id = {d["id"]: d for d in self.catalog.get("destinations", [])}
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for image_row, value in enumerate(df[self.source_column]):
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            image_path = payload.get("image_path")
            image_name = payload.get("image_name", "")
            detections = payload.get("detections", [])

            verified = [d for d in detections if isinstance(d, dict) and d.get("answer") == "yes"
                        and d.get("destination_id") in self.dest_by_id]
            # false-premise material: expected features of verified destinations
            fp = []
            for d in verified:
                dest = self.dest_by_id[d["destination_id"]]
                goal_text = (dest.get("goals", [{}])[0] or {}).get("text", "")
                grp = (dest.get("groups", []) or ["wheelchair"])[0]
                for feat in dest.get("expected_features", []):
                    fp.append({"feature": feat, "goal_text": goal_text, "group": grp})

            for d in verified:
                dest = self.dest_by_id[d["destination_id"]]
                for goal in dest.get("goals", []):
                    for grp in dest.get("groups", []):
                        rows.append(dumps_cell({
                            "image_path": image_path,
                            "image_name": image_name,
                            "image_row": image_row,
                            "goal_id": goal.get("id", ""),
                            "goal_text": goal.get("text", ""),
                            "destination": dest.get("id", ""),
                            "region": d.get("region", ""),
                            "group": grp,
                            "group_definition": self.group_def.get(grp, ""),
                            "false_premise": fp,
                        }))
        if not rows:
            raise RuntimeError(f"no goal/group cell-queries produced from {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class TableByImageLoader(BaseDataLoader):
    """S3->S4: regroup verified filled cells into one goals x groups table per image.

    Optionally drops cells whose verification gate failed; derives the table's
    cannot_tell material from cells with outcome 'cannot_tell'.
    """

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.cell_column = self.config.get("cell_column", "cell_item")
        self.gate_column = self.config.get("gate_column")  # optional
        self.output_column = self.config.get("output_column", "table_json")
        self.require_contrast = bool(self.config.get("require_contrast", True))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.cell_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.cell_column!r}")
        gates = None
        if self.gate_column and self.gate_column in df.columns:
            gates = df[self.gate_column].tolist()

        tables: dict[int, dict] = {}
        order: list[int] = []
        for i, value in enumerate(df[self.cell_column]):
            try:
                cell = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(cell, dict) or cell.get("error"):
                continue
            if gates is not None:
                try:
                    g = json.loads(gates[i])
                    if g.get("error") or not g.get("pass"):
                        continue
                except (TypeError, json.JSONDecodeError):
                    continue
            key = cell.get("image_row", cell.get("image_path"))
            if key not in tables:
                tables[key] = {
                    "image_path": cell.get("image_path"),
                    "image_name": cell.get("image_name", ""),
                    "cells": [],
                    "false_premise": cell.get("false_premise", []),
                    "cannot_tell": [],
                }
                order.append(key)
            entry = tables[key]
            entry["cells"].append({
                "goal_id": cell.get("goal_id", ""),
                "goal_text": cell.get("goal_text", ""),
                "destination": cell.get("destination", ""),
                "group": cell.get("group", ""),
                "group_definition": cell.get("group_definition", ""),
                "outcome": cell.get("outcome", ""),
                "blocking_conditions": cell.get("blocking_conditions", []),
                "route": cell.get("route", ""),
            })
            if cell.get("outcome") == "cannot_tell":
                entry["cannot_tell"].append({"goal_text": cell.get("goal_text", ""), "group": cell.get("group", "")})

        rows = []
        for key in order:
            entry = tables[key]
            if self.require_contrast and not _has_contrast(entry["cells"]):
                continue
            rows.append(dumps_cell(entry))
        if not rows:
            raise RuntimeError("no images with a non-uniform (contrastful) table")
        return pd.DataFrame({self.output_column: rows})


def _has_contrast(cells: list[dict]) -> bool:
    """A5: an interesting table has, for some goal, differing outcomes across groups."""
    by_goal: dict[str, set] = {}
    for c in cells:
        by_goal.setdefault(c.get("goal_id", ""), set()).add(c.get("outcome", ""))
    return any(len(outcomes) >= 2 for outcomes in by_goal.values())
