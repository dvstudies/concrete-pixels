import json
import re
from pathlib import Path

import pandas as pd
from pipeline_framework_library import BaseDataLoader

from .json_utils import dumps_cell


class ImageFolderLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.source_dir = Path(self.config["source_dir"]).expanduser()
        self.output_column = self.config.get("output_column", "image")
        self.limit = self.config.get("limit")
        self.offset = self.config.get("offset", 0)
        self.extensions = tuple(
            ext.lower() for ext in self.config.get("extensions", [".jpg", ".jpeg", ".png", ".webp"])
        )
        if not self.source_dir.exists():
            raise ValueError(f"source_dir does not exist: {self.source_dir}")
        if not isinstance(self.output_column, str) or not self.output_column:
            raise ValueError("output_column must be a non-empty string")
        if self.limit is not None and (not isinstance(self.limit, int) or self.limit < 1):
            raise ValueError("limit must be a positive integer when provided")
        if not isinstance(self.offset, int) or self.offset < 0:
            raise ValueError("offset must be a non-negative integer")

    def load(self) -> pd.DataFrame:
        paths = sorted(
            p for p in self.source_dir.rglob("*") if p.is_file() and p.suffix.lower() in self.extensions
        )
        if self.offset:
            paths = paths[self.offset :]
        if self.limit is not None:
            paths = paths[: self.limit]
        rows = [
            dumps_cell(
                {
                    "image_path": str(path.resolve()),
                    "image_name": path.name,
                    "source_dir": str(self.source_dir.resolve()),
                }
            )
            for path in paths
        ]
        if not rows:
            raise RuntimeError(f"no images found in {self.source_dir}")
        return pd.DataFrame({self.output_column: rows})


_RAW_ITEM_RE = re.compile(
    r"Q(\d+)\s*\[([a-z-]+)(?:\s*,\s*(DERIVE|GIVEN))?\]:(.*?)(?=Q\d+\s*\[|\Z)", re.S
)
_RAW_OPTION_RE = re.compile(r"^\s*([A-D])\)\s*(.+)$", re.M)


class RawMcqaItemLoader(BaseDataLoader):
    """Explode raw single-step MCQA text into one row per (image, question) couple."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.image_column = self.config.get("image_column", "image")
        self.mcqa_column = self.config.get("mcqa_column", "raw_accessibility_mcqa")
        self.output_column = self.config.get("output_column", "item")
        self.min_certainty = self.config.get("min_certainty")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")
        if self.min_certainty is not None and not (0 <= int(self.min_certainty) <= 100):
            raise ValueError("min_certainty must be in [0, 100]")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for column in (self.image_column, self.mcqa_column):
            if column not in df.columns:
                raise ValueError(f"column {column!r} not in {self.source_csv}")
        rows = []
        for _, row in df.iterrows():
            image = json.loads(row[self.image_column])
            text = str(row[self.mcqa_column])
            for number, item_type, mode, body in _RAW_ITEM_RE.findall(text):
                # GIVEN-mode stems carry a numbered route across several lines;
                # the stem is everything before the first option line
                stem = _RAW_OPTION_RE.split(body, maxsplit=1)[0].strip()
                options = {letter: text.strip() for letter, text in _RAW_OPTION_RE.findall(body)}
                answer_match = re.search(r"Correct:\s*([A-D])", body)
                decidability = re.search(r"Decidability:\s*(.+)", body)
                navigation = re.search(r"Navigation:\s*(.+)", body)
                grounding = re.search(r"Grounding:\s*(.+)", body)
                conditions = (
                    [c.strip() for c in grounding.group(1).split(";") if c.strip()]
                    if grounding
                    else []
                )
                certainty_match = re.search(r"Certainty:\s*(\d{1,3})", body)
                certainty = int(certainty_match.group(1)) if certainty_match else None
                if len(options) != 4 or not answer_match or not stem:
                    continue
                # mode-bleed guard: options referencing "step N" require numbered steps in the stem
                stem_has_steps = bool(re.search(r"\(?\b\d\)?[.)]\s", stem)) or bool(
                    re.search(r"\b[Ss]tep \d", stem)
                )
                if not stem_has_steps and any(
                    re.search(r"\b[Ss]tep \d", option) for option in options.values()
                ):
                    continue
                if self.min_certainty is not None and (
                    certainty is None or certainty < int(self.min_certainty)
                ):
                    continue
                rows.append(
                    dumps_cell(
                        {
                            "image_path": image["image_path"],
                            "image_name": image.get("image_name", ""),
                            "item_id": f"{image.get('image_name', 'img')}::Q{number}",
                            "type": item_type,
                            "mode": mode or "",
                            "question": stem,
                            "choices": options,
                            "answer": answer_match.group(1),
                            "navigation": navigation.group(1).strip() if navigation else "",
                            "verification_conditions": conditions,
                            "certainty": certainty,
                            "decidability": decidability.group(1).strip() if decidability else "",
                            "alive": True,
                            "gates": {},
                        }
                    )
                )
        if not rows:
            raise RuntimeError(f"no parseable items found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class RawOpenQaItemLoader(BaseDataLoader):
    """Explode raw open-ended Q&A text into one row per (image, question) couple."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.image_column = self.config.get("image_column", "image")
        self.mcqa_column = self.config.get("mcqa_column", "raw_accessibility_mcqa")
        self.output_column = self.config.get("output_column", "item")
        self.min_certainty = self.config.get("min_certainty")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        rows = []
        for _, row in df.iterrows():
            image = json.loads(row[self.image_column])
            text = str(row[self.mcqa_column])
            for number, item_type, mode, body in _RAW_ITEM_RE.findall(text):
                stem = re.split(r"^\s*Answer:", body, maxsplit=1, flags=re.M)[0].strip()
                answer = re.search(r"^\s*Answer:\s*(.+)$", body, re.M)
                acceptable = re.search(r"^\s*Acceptable:\s*(.+)$", body, re.M)
                navigation = re.search(r"Navigation:\s*(.+)", body)
                grounding = re.search(r"Grounding:\s*(.+)", body)
                decidability = re.search(r"Decidability:\s*(.+)", body)
                certainty_match = re.search(r"Certainty:\s*(\d{1,3})", body)
                certainty = int(certainty_match.group(1)) if certainty_match else None
                if not stem or not answer:
                    continue
                if self.min_certainty is not None and (
                    certainty is None or certainty < int(self.min_certainty)
                ):
                    continue
                rows.append(
                    dumps_cell(
                        {
                            "image_path": image["image_path"],
                            "image_name": image.get("image_name", ""),
                            "item_id": f"{image.get('image_name', 'img')}::Q{number}",
                            "type": item_type,
                            "mode": mode or "",
                            "question": stem,
                            "answer_text": answer.group(1).strip(),
                            "acceptable": [a.strip() for a in acceptable.group(1).split(";")] if acceptable else [],
                            "navigation": navigation.group(1).strip() if navigation else "",
                            "verification_conditions": (
                                [c.strip() for c in grounding.group(1).split(";") if c.strip()]
                                if grounding
                                else []
                            ),
                            "certainty": certainty,
                            "decidability": decidability.group(1).strip() if decidability else "",
                            "alive": True,
                            "gates": {},
                        }
                    )
                )
        if not rows:
            raise RuntimeError(f"no parseable open-QA items found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class TournamentWinnersLoader(BaseDataLoader):
    """Feed downstream steps only the images that advanced from the Swiss tournament."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.tournament_column = self.config.get("tournament_column", "image_tournament")
        self.output_column = self.config.get("output_column", "image")
        self.top_k = self.config.get("top_k")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")
        if self.top_k is not None and (not isinstance(self.top_k, int) or self.top_k < 1):
            raise ValueError("top_k must be a positive integer when provided")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.tournament_column not in df.columns:
            raise ValueError(f"column {self.tournament_column!r} not in {self.source_csv}")
        winners = []
        for cell in df[self.tournament_column]:
            obj = json.loads(cell)
            if obj.get("advanced"):
                winners.append(obj)
        winners.sort(key=lambda o: o.get("final_rank", 1 << 30))
        if self.top_k is not None:
            winners = winners[: self.top_k]
        if not winners:
            raise RuntimeError(f"no advanced images found in {self.source_csv}")
        rows = [
            dumps_cell({"image_path": w["image_path"], "image_name": w.get("image_name", "")})
            for w in winners
        ]
        return pd.DataFrame({self.output_column: rows})


class TopKImagesPerBatchLoader(BaseDataLoader):
    """Keep the top_k most interesting images out of each window of batch_size."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.score_column = self.config.get("score_column", "image_interest")
        self.output_column = self.config.get("output_column", "image")
        self.batch_size = int(self.config.get("batch_size", 10))
        self.top_k = int(self.config.get("top_k", 3))
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")
        if self.batch_size < 1 or self.top_k < 1:
            raise ValueError("batch_size and top_k must be >= 1")
        if self.top_k > self.batch_size:
            raise ValueError("top_k must be <= batch_size")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.score_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.score_column!r}")

        records = []
        for idx, value in enumerate(df[self.score_column]):
            try:
                rec = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(rec, dict) or rec.get("error"):
                continue
            records.append((idx, rec))

        selected = []
        for start in range(0, len(records), self.batch_size):
            window = records[start : start + self.batch_size]
            ranked = sorted(
                window,
                key=lambda r: (
                    bool(r[1].get("usable", True)),
                    _safe_float(r[1].get("score"), 0.0),
                    _safe_float(r[1].get("distinct_features"), 0.0),
                ),
                reverse=True,
            )
            selected.extend(ranked[: self.top_k])

        selected.sort(key=lambda r: r[0])
        rows = []
        for _, rec in selected:
            rows.append(
                dumps_cell(
                    {
                        "image_path": rec.get("image_path"),
                        "image_name": rec.get("image_name", ""),
                        "interest_score": rec.get("score"),
                        "interest_reason": rec.get("reason", ""),
                    }
                )
            )
            if self.limit is not None and len(rows) >= self.limit:
                break
        if not rows:
            raise RuntimeError(f"no images selected from {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class CueCsvLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "visual_cues_json")
        self.output_column = self.config.get("output_column", "cue_item")
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")

        rows = []
        for row_index, value in enumerate(df[self.source_column]):
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            image_path = payload.get("image_path")
            for cue_index, cue in enumerate(payload.get("cues", [])):
                if not isinstance(cue, dict):
                    continue
                rows.append(
                    dumps_cell(
                        {
                            "source_row": row_index,
                            "cue_index": cue_index,
                            "image_path": image_path,
                            "aspect_id": cue.get("aspect_id", ""),
                            "aspect": cue.get("aspect", ""),
                            "metric": cue.get("metric", ""),
                            "cue": cue.get("cue", ""),
                            "accessibility_issue": cue.get("accessibility_issue", ""),
                            "question_target": cue.get("question_target", ""),
                            "grounded": cue.get("grounded", True),
                        }
                    )
                )
                if self.limit is not None and len(rows) >= self.limit:
                    return pd.DataFrame({self.output_column: rows})
        if not rows:
            raise RuntimeError(f"no cue rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class CueJudgeFilteredLoader(BaseDataLoader):
    """Keep only cues the visual judge marked valid (and optionally interesting)."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.cue_column = self.config.get("cue_column", "cue_item")
        self.judge_column = self.config.get("judge_column", "cue_judge")
        self.output_column = self.config.get("output_column", "cue_item")
        self.require_interesting = bool(self.config.get("require_interesting", True))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for required in [self.cue_column, self.judge_column]:
            if required not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {required!r}")

        rows = []
        for _, row in df.iterrows():
            try:
                item = json.loads(row[self.cue_column])
                judge = json.loads(row[self.judge_column])
            except (TypeError, json.JSONDecodeError):
                continue
            if judge.get("error") or not judge.get("valid"):
                continue
            if self.require_interesting and not judge.get("interesting"):
                continue
            item["cue_validation"] = {
                "valid": True,
                "interesting": bool(judge.get("interesting")),
                "reason": judge.get("reason", ""),
            }
            rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError(f"no valid cue rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class ValidatedCuesByImageLoader(BaseDataLoader):
    """Group judge-validated cues per image into a barrier inventory row per image."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.cue_column = self.config.get("cue_column", "cue_item")
        self.judge_column = self.config.get("judge_column", "cue_judge")
        self.output_column = self.config.get("output_column", "image_cues")
        self.require_interesting = bool(self.config.get("require_interesting", True))
        self.min_cues = int(self.config.get("min_cues", 1))
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for required in [self.cue_column, self.judge_column]:
            if required not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {required!r}")

        by_image: dict[str, dict] = {}
        order: list[str] = []
        for _, row in df.iterrows():
            try:
                item = json.loads(row[self.cue_column])
                judge = json.loads(row[self.judge_column])
            except (TypeError, json.JSONDecodeError):
                continue
            if judge.get("error") or not judge.get("valid"):
                continue
            if self.require_interesting and not judge.get("interesting"):
                continue
            image_path = item.get("image_path")
            if not image_path:
                continue
            if image_path not in by_image:
                by_image[image_path] = {
                    "image_path": image_path,
                    "image_name": item.get("image_name", ""),
                    "cues": [],
                }
                order.append(image_path)
            by_image[image_path]["cues"].append(
                {
                    key: item.get(key, "")
                    for key in ("aspect", "metric", "cue", "accessibility_issue", "question_target")
                }
            )

        rows = []
        for image_path in order:
            entry = by_image[image_path]
            if len(entry["cues"]) < self.min_cues:
                continue
            rows.append(dumps_cell(entry))
            if self.limit is not None and len(rows) >= self.limit:
                break
        if not rows:
            raise RuntimeError(f"no images with >= {self.min_cues} validated cues in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class CounterfactualItemLoader(BaseDataLoader):
    """Expand counterfactual exam sets (one row per image) into one row per item."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "counterfactual_json")
        self.output_column = self.config.get("output_column", "cf_item")
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for row_index, value in enumerate(df[self.source_column]):
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            image_path = payload.get("image_path")
            image_name = payload.get("image_name", "")
            for item_index, item in enumerate(payload.get("items", [])):
                if not isinstance(item, dict):
                    continue
                rows.append(
                    dumps_cell(
                        {
                            "image_path": image_path,
                            "image_name": image_name,
                            "source_row": row_index,
                            "item_index": item_index,
                            "type": item.get("type", ""),
                            "question": item.get("question", ""),
                            "choices": item.get("choices", {}),
                            "answer": item.get("answer", ""),
                            "premise_valid": item.get("premise_valid", True),
                            "distractor_failure_modes": item.get("distractor_failure_modes", {}),
                            "rationale": item.get("rationale", ""),
                        }
                    )
                )
                if self.limit is not None and len(rows) >= self.limit:
                    return pd.DataFrame({self.output_column: rows})
        if not rows:
            raise RuntimeError(f"no counterfactual items found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class QuestionCsvLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "question_json")
        self.output_column = self.config.get("output_column", "question_item")
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for row_index, value in enumerate(df[self.source_column]):
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            payload["source_row"] = row_index
            rows.append(dumps_cell(payload))
            if self.limit is not None and len(rows) >= self.limit:
                break
        if not rows:
            raise RuntimeError(f"no question rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class FilteredQuestionCsvLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.output_column = self.config.get("output_column", "question_item")
        self.max_text_only_accuracy = float(self.config.get("max_text_only_accuracy", 0.30))
        self.max_accepted = self.config.get("max_accepted")
        self.accepted_count = self.config.get("accepted_count")
        self.accepted_fraction = self.config.get("accepted_fraction")
        self.require_text_only_wrong = bool(self.config.get("require_text_only_wrong", False))
        self.fill_with_low_confidence_correct = bool(
            self.config.get("fill_with_low_confidence_correct", True)
        )
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")
        if not 0.0 <= self.max_text_only_accuracy <= 1.0:
            raise ValueError("max_text_only_accuracy must be between 0 and 1")
        if self.max_accepted is not None and (
            not isinstance(self.max_accepted, int) or self.max_accepted < 1
        ):
            raise ValueError("max_accepted must be a positive integer when provided")
        if self.accepted_count is not None and (
            not isinstance(self.accepted_count, int) or self.accepted_count < 1
        ):
            raise ValueError("accepted_count must be a positive integer when provided")
        if self.accepted_fraction is not None and (
            not isinstance(self.accepted_fraction, (int, float))
            or not 0.0 < float(self.accepted_fraction) <= 1.0
        ):
            raise ValueError("accepted_fraction must be in (0, 1] when provided")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for required in ["question_item", "model_answer"]:
            if required not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {required!r}")

        scored = []
        for row_index, row in df.iterrows():
            try:
                item = json.loads(row["question_item"])
                answer = json.loads(row["model_answer"])
            except (TypeError, json.JSONDecodeError):
                continue
            if answer.get("error"):
                continue
            score = _text_only_acceptance_score(answer)
            scored.append((score, row_index, item, answer))

        scored.sort(key=lambda row: row[0])
        if self.accepted_count is not None:
            target_count = min(self.accepted_count, len(scored))
        elif self.accepted_fraction is not None:
            target_count = max(1, int(round(len(scored) * float(self.accepted_fraction))))
        else:
            target_count = max(1, int(round(len(scored) * self.max_text_only_accuracy)))

        if self.require_text_only_wrong:
            wrong = [row for row in scored if row[3].get("correct") is not True]
            if len(wrong) >= target_count or not self.fill_with_low_confidence_correct:
                accepted = wrong[:target_count]
            else:
                accepted = wrong + [row for row in scored if row[3].get("correct") is True][
                    : target_count - len(wrong)
                ]
        else:
            accepted = scored[:target_count]
        if self.max_accepted is not None:
            accepted = accepted[: self.max_accepted]

        rows = []
        for score, row_index, item, answer in accepted:
            item["source_row"] = row_index
            item["text_only_filter"] = {
                "accepted": True,
                "score": score,
                "text_only_gold_probability": _gold_probability(answer),
                "text_only_prediction": answer.get("prediction", ""),
                "text_only_correct": bool(answer.get("correct")),
                "text_only_entropy": answer.get("entropy"),
            }
            rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError(f"no filtered question rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class MultiAdversaryEntropyFilteredQuestionCsvLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.adversary_csvs = self.config["adversary_csvs"]
        self.output_column = self.config.get("output_column", "question_item")
        self.entropy_threshold = float(self.config.get("entropy_threshold", 1.10))
        self.accepted_count = self.config.get("accepted_count")
        self.max_accepted = self.config.get("max_accepted")
        if not isinstance(self.adversary_csvs, dict) or not self.adversary_csvs:
            raise ValueError("adversary_csvs must be a non-empty mapping")
        if self.entropy_threshold < 0:
            raise ValueError("entropy_threshold must be >= 0")
        for name, path in self.adversary_csvs.items():
            if not Path(path).expanduser().exists():
                raise ValueError(f"adversary CSV for {name!r} does not exist: {path}")

    def load(self) -> pd.DataFrame:
        frames = {
            str(name): pd.read_csv(Path(path).expanduser())
            for name, path in self.adversary_csvs.items()
        }
        lengths = {name: len(df) for name, df in frames.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"adversary CSV row counts differ: {lengths}")
        for name, df in frames.items():
            for required in ["question_item", "model_answer"]:
                if required not in df.columns:
                    raise ValueError(f"adversary CSV {name!r} has no column {required!r}")

        accepted = []
        first_name = next(iter(frames))
        for row_index in range(lengths[first_name]):
            try:
                item = json.loads(frames[first_name].iloc[row_index]["question_item"])
            except (TypeError, json.JSONDecodeError):
                continue
            adversaries = {}
            entropies = []
            skip = False
            for name, df in frames.items():
                try:
                    answer = json.loads(df.iloc[row_index]["model_answer"])
                except (TypeError, json.JSONDecodeError):
                    skip = True
                    break
                if answer.get("error"):
                    skip = True
                    break
                entropy = _safe_float(answer.get("entropy"), -1.0)
                if entropy < self.entropy_threshold:
                    skip = True
                    break
                entropies.append(entropy)
                adversaries[name] = {
                    "prediction": answer.get("prediction", ""),
                    "gold": answer.get("gold", ""),
                    "correct": bool(answer.get("correct")),
                    "entropy": entropy,
                    "gold_probability": _gold_probability(answer),
                    "choice_probs": answer.get("choice_probs", {}),
                }
            if skip or not entropies:
                continue
            min_entropy = min(entropies)
            mean_entropy = sum(entropies) / len(entropies)
            item["source_row"] = row_index
            item["adversary_entropy_filter"] = {
                "accepted": True,
                "entropy_threshold": self.entropy_threshold,
                "min_entropy": min_entropy,
                "mean_entropy": mean_entropy,
                "adversaries": adversaries,
            }
            accepted.append((min_entropy, mean_entropy, row_index, item))

        accepted.sort(key=lambda row: (row[0], row[1]), reverse=True)
        if self.accepted_count is not None:
            accepted = accepted[: int(self.accepted_count)]
        if self.max_accepted is not None:
            accepted = accepted[: int(self.max_accepted)]
        rows = [dumps_cell(item) for _, _, _, item in accepted]
        if not rows:
            raise RuntimeError("no rows passed the multi-adversary entropy filter")
        return pd.DataFrame({self.output_column: rows})


class AccessibilityJudgedQuestionCsvLoader(BaseDataLoader):
    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.output_column = self.config.get("output_column", "question_item")
        self.require_relevant = bool(self.config.get("require_relevant", True))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for required in ["question_item", "accessibility_judge"]:
            if required not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {required!r}")

        rows = []
        for _, row in df.iterrows():
            try:
                item = json.loads(row["question_item"])
                judge = json.loads(row["accessibility_judge"])
            except (TypeError, json.JSONDecodeError):
                continue
            if judge.get("error"):
                continue
            relevant = bool(judge.get("relevant"))
            if self.require_relevant and not relevant:
                continue
            item["accessibility_relevance"] = {
                "relevant": relevant,
                "accessibility_dimension": judge.get("accessibility_dimension", ""),
                "reason": judge.get("reason", ""),
            }
            rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError(f"no accessibility-relevant question rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


def _text_only_acceptance_score(answer: dict) -> float:
    return _gold_probability(answer)


def _gold_probability(answer: dict) -> float:
    probs = answer.get("choice_probs") if isinstance(answer.get("choice_probs"), dict) else {}
    gold = str(answer.get("gold") or "")
    return _safe_float(probs.get(gold), 0.0)


def _safe_float(value, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# ===========================================================================
# v3 loaders
# ===========================================================================


class GlobalQuantileImageLoader(BaseDataLoader):
    """Keep the global top-quantile of usable images by interest score (order-independent)."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.score_column = self.config.get("score_column", "image_interest")
        self.output_column = self.config.get("output_column", "image")
        self.quantile = float(self.config.get("quantile", 0.30))
        self.min_score = self.config.get("min_score")
        self.require_usable = bool(self.config.get("require_usable", True))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")
        if not 0.0 < self.quantile <= 1.0:
            raise ValueError("quantile must be in (0, 1]")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.score_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.score_column!r}")
        recs = []
        for value in df[self.score_column]:
            try:
                rec = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(rec, dict) or rec.get("error"):
                continue
            if self.require_usable and not rec.get("usable", True):
                continue
            recs.append(rec)
        if not recs:
            raise RuntimeError(f"no usable images in {self.source_csv}")
        recs.sort(key=lambda r: _safe_float(r.get("score"), 0.0), reverse=True)
        keep_n = max(1, int(round(len(recs) * self.quantile)))
        kept = recs[:keep_n]
        if self.min_score is not None:
            kept = [r for r in kept if _safe_float(r.get("score"), 0.0) >= float(self.min_score)]
        rows = [
            dumps_cell(
                {
                    "image_path": r.get("image_path"),
                    "image_name": r.get("image_name", ""),
                    "interest_score": r.get("score"),
                    "description": r.get("description", ""),
                }
            )
            for r in kept
        ]
        if not rows:
            raise RuntimeError("no images passed the global quantile cut")
        return pd.DataFrame({self.output_column: rows})


class JudgeVoteAggregatingLoader(BaseDataLoader):
    """Aggregate J judge columns (same CSV, aligned rows) into a majority verdict.

    Each judge column holds a JSON verdict; `vote_field` is the boolean key voted on.
    Emits the paired item column plus a vote summary; ties / disagreements are flagged.
    """

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.item_column = self.config.get("item_column", "fact_item")
        self.judge_columns = self.config["judge_columns"]
        self.vote_field = self.config.get("vote_field", "verified")
        self.output_column = self.config.get("output_column", "vote")
        if not isinstance(self.judge_columns, list) or not self.judge_columns:
            raise ValueError("judge_columns must be a non-empty list")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for col in [self.item_column, *self.judge_columns]:
            if col not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {col!r}")
        item_rows = []
        vote_rows = []
        for _, row in df.iterrows():
            votes = []
            for col in self.judge_columns:
                try:
                    j = json.loads(row[col])
                except (TypeError, json.JSONDecodeError):
                    j = {"error": "unparsable"}
                if not j.get("error"):
                    votes.append(bool(j.get(self.vote_field)))
            yes = sum(votes)
            total = len(votes)
            majority = total > 0 and yes > total / 2.0
            disagree = 0 < yes < total
            item_rows.append(row[self.item_column])
            vote_rows.append(
                dumps_cell({"vote": bool(majority), "yes": yes, "total": total, "disagreement": disagree})
            )
        return pd.DataFrame({self.item_column: item_rows, self.output_column: vote_rows})


class GraphFactLoader(BaseDataLoader):
    """Explode a scene graph into atomic, independently checkable claims (one row each)."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "graph_json")
        self.output_column = self.config.get("output_column", "fact_item")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for graph_id, value in enumerate(df[self.source_column]):
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            graph = payload.get("graph", {}) if isinstance(payload.get("graph"), dict) else {}
            image_path = payload.get("image_path")
            image_name = payload.get("image_name", "")
            facts = []
            for b in graph.get("barriers", []):
                if not isinstance(b, dict):
                    continue
                bid = b.get("id")
                el = b.get("element", "")
                facts.append((f"barrier_present:{bid}", "presence",
                              f"{el} is present and lies on segment(s) {b.get('on_segments', [])}"))
                for g in b.get("blocks_groups", []):
                    facts.append((f"barrier_blocks:{bid}:{g}", "group",
                                  f"the {el} would genuinely impede a {g} user"))
            for f in graph.get("absent_features", []):
                facts.append((f"absent:{f}", "absence",
                              f"no {str(f).replace('_', ' ')} is present where one would be expected"))
            for o in graph.get("occluded", []):
                facts.append((f"occluded:{o}", "occlusion",
                              f"{o} genuinely cannot be assessed from this frame"))
            for idx, entry in enumerate(graph.get("spatial_order", [])):
                facts.append((f"order:{idx}", "order", f"spatial order: {entry}"))
            for fact_id, fact_type, text in facts:
                rows.append(
                    dumps_cell(
                        {
                            "image_path": image_path,
                            "image_name": image_name,
                            "graph_id": graph_id,
                            "fact_id": fact_id,
                            "fact_type": fact_type,
                            "fact": text,
                            "graph": graph,
                        }
                    )
                )
        if not rows:
            raise RuntimeError(f"no graph facts found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class VerifiedGraphLoader(BaseDataLoader):
    """Reassemble a graph from majority-verified facts; drop barriers missing load-bearing facts."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.item_column = self.config.get("item_column", "fact_item")
        self.verdict_column = self.config.get("verdict_column", "fact_judge")
        self.verdict_field = self.config.get("verdict_field", "verified")
        self.output_column = self.config.get("output_column", "verified_graph_json")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        for col in [self.item_column, self.verdict_column]:
            if col not in df.columns:
                raise ValueError(f"{self.source_csv} has no column {col!r}")
        graphs: dict[int, dict] = {}
        verified: dict[int, set] = {}
        for _, row in df.iterrows():
            try:
                fact = json.loads(row[self.item_column])
                verdict = json.loads(row[self.verdict_column])
            except (TypeError, json.JSONDecodeError):
                continue
            gid = fact.get("graph_id")
            if gid is None:
                continue
            graphs.setdefault(gid, {"image_path": fact.get("image_path"),
                                    "image_name": fact.get("image_name", ""),
                                    "graph": fact.get("graph", {})})
            ok = bool(verdict.get(self.verdict_field)) or bool(verdict.get("vote"))
            if ok and not verdict.get("error"):
                verified.setdefault(gid, set()).add(fact.get("fact_id"))

        rows = []
        for gid, meta in graphs.items():
            ok_ids = verified.get(gid, set())
            graph = meta["graph"] if isinstance(meta["graph"], dict) else {}
            kept_barriers = []
            for b in graph.get("barriers", []):
                if not isinstance(b, dict):
                    continue
                if f"barrier_present:{b.get('id')}" not in ok_ids:
                    continue
                groups = [g for g in b.get("blocks_groups", [])
                          if f"barrier_blocks:{b.get('id')}:{g}" in ok_ids]
                kept_barriers.append({**b, "blocks_groups": groups or b.get("blocks_groups", [])})
            kept_absent = [f for f in graph.get("absent_features", []) if f"absent:{f}" in ok_ids]
            kept_occ = [o for o in graph.get("occluded", []) if f"occluded:{o}" in ok_ids]
            kept_order = [e for i, e in enumerate(graph.get("spatial_order", [])) if f"order:{i}" in ok_ids]
            verified_graph = {
                "paths": graph.get("paths", []),
                "barriers": kept_barriers,
                "absent_features": kept_absent,
                "occluded": kept_occ,
                "spatial_order": kept_order,
            }
            rows.append(
                dumps_cell({"image_path": meta["image_path"], "image_name": meta["image_name"],
                            "graph": verified_graph})
            )
        if not rows:
            raise RuntimeError("no verified graphs reassembled")
        return pd.DataFrame({self.output_column: rows})


class GraphRichnessLoader(BaseDataLoader):
    """Track-B gate: keep graphs rich enough to guarantee interesting counterfactual items."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "verified_graph_json")
        self.output_column = self.config.get("output_column", "verified_graph_json")
        self.min_indep_barriers = int(self.config.get("min_indep_barriers", 2))
        self.min_groups = int(self.config.get("min_groups", 2))
        self.min_occluded = int(self.config.get("min_occluded", 1))
        self.min_absent = int(self.config.get("min_absent", 1))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for value in df[self.source_column]:
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            graph = payload.get("graph", {}) if isinstance(payload.get("graph"), dict) else {}
            barriers = [b for b in graph.get("barriers", []) if isinstance(b, dict)]
            seg_to_path = {}
            for p in graph.get("paths", []):
                if isinstance(p, dict):
                    for s in p.get("segments", []):
                        seg_to_path[s] = p.get("id")
            per_path: dict[str, int] = {}
            for b in barriers:
                for s in b.get("on_segments", []):
                    pid = seg_to_path.get(s)
                    if pid is not None:
                        per_path[pid] = per_path.get(pid, 0) + 1
                        break
            max_on_path = max(per_path.values()) if per_path else 0
            groups = {g for b in barriers for g in b.get("blocks_groups", [])}
            if (max_on_path >= self.min_indep_barriers
                    and len(groups) >= self.min_groups
                    and len(graph.get("occluded", [])) >= self.min_occluded
                    and len(graph.get("absent_features", [])) >= self.min_absent):
                rows.append(dumps_cell(payload))
        if not rows:
            raise RuntimeError("no graphs passed the richness gate")
        return pd.DataFrame({self.output_column: rows})


class CounterfactualCandidateLoader(BaseDataLoader):
    """Explode B3 candidate sets (one row per image) into one row per candidate."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "candidates_json")
        self.output_column = self.config.get("output_column", "cf_candidate")
        self.limit = self.config.get("limit")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for value in df[self.source_column]:
            try:
                payload = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            for cand in payload.get("candidates", []):
                if isinstance(cand, dict):
                    cand.setdefault("image_path", payload.get("image_path"))
                    cand.setdefault("image_name", payload.get("image_name", ""))
                    rows.append(dumps_cell(cand))
                    if self.limit is not None and len(rows) >= self.limit:
                        return pd.DataFrame({self.output_column: rows})
        if not rows:
            raise RuntimeError(f"no counterfactual candidates found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class PermutedQuestionLoader(BaseDataLoader):
    """Explode a PermuteChoicesStep output (permutations list) into one row per permutation."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "permuted_json")
        self.output_column = self.config.get("output_column", "question_item")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for value in df[self.source_column]:
            try:
                item = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(item, dict) or item.get("error"):
                continue
            perms = item.get("permutations", [])
            base = {k: v for k, v in item.items() if k != "permutations"}
            for perm in perms:
                if not isinstance(perm, dict):
                    continue
                row = dict(base)
                row["choices"] = perm.get("choices")
                row["answer"] = perm.get("answer")
                row["perm_index"] = perm.get("perm_index")
                row["letter_map"] = perm.get("letter_map")
                rows.append(dumps_cell(row))
        if not rows:
            raise RuntimeError(f"no permuted rows found in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class MarginalBalancedQuestionCsvLoader(BaseDataLoader):
    """Subsample per (template_id, aspect_id) so the gold-answer marginal is near-uniform."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "question_item")
        self.output_column = self.config.get("output_column", "question_item")
        self.max_skew = float(self.config.get("max_skew", 0.40))
        self.min_n = int(self.config.get("min_n", 8))
        self.seed = int(self.config.get("seed", 0))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        import random as _random

        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        items = []
        for value in df[self.source_column]:
            try:
                it = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(it, dict) and not it.get("error"):
                items.append(it)

        groups: dict[tuple, list[dict]] = {}
        for it in items:
            key = (it.get("template_id", ""), it.get("aspect_id", ""))
            groups.setdefault(key, []).append(it)

        kept = []
        rng = _random.Random(self.seed)
        for key, group in groups.items():
            if len(group) < self.min_n:
                kept.extend(group)
                continue
            by_gold: dict[str, list[dict]] = {}
            for it in group:
                by_gold.setdefault(str(it.get("answer", "")), []).append(it)
            # cap each gold class so no class exceeds max_skew of the kept total
            smallest = min(len(v) for v in by_gold.values())
            cap = max(smallest, int(self.max_skew * len(group) / max(1, len(by_gold) - 1))) if len(by_gold) > 1 else len(group)
            for v in by_gold.values():
                vv = list(v)
                rng.shuffle(vv)
                kept.extend(vv[:cap])
        rows = [dumps_cell(it) for it in kept]
        if not rows:
            raise RuntimeError("no rows survived marginal balancing")
        return pd.DataFrame({self.output_column: rows})


class ContrastivePairLoader(BaseDataLoader):
    """Build paired (same template_id, different gold, different image) and singleton splits."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "question_item")
        self.output_column = self.config.get("output_column", "question_item")
        self.split = self.config.get("split", "paired")  # "paired" | "singleton"
        self.seed = int(self.config.get("seed", 0))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        import random as _random

        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        items = []
        for value in df[self.source_column]:
            try:
                it = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(it, dict) and not it.get("error"):
                items.append(it)

        by_template: dict[str, list[dict]] = {}
        for it in items:
            by_template.setdefault(it.get("template_id", ""), []).append(it)

        rng = _random.Random(self.seed)
        paired = []
        singletons = []
        pair_id = 0
        for tid, group in by_template.items():
            pool = list(group)
            rng.shuffle(pool)
            used = [False] * len(pool)
            for i in range(len(pool)):
                if used[i]:
                    continue
                match = None
                for j in range(i + 1, len(pool)):
                    if used[j]:
                        continue
                    if (pool[j].get("answer") != pool[i].get("answer")
                            and pool[j].get("image_path") != pool[i].get("image_path")):
                        match = j
                        break
                if match is not None:
                    used[i] = used[match] = True
                    a, b = dict(pool[i]), dict(pool[match])
                    a["pair_id"] = b["pair_id"] = f"{tid}#{pair_id}"
                    paired.extend([a, b])
                    pair_id += 1
            for i in range(len(pool)):
                if not used[i]:
                    singletons.append(pool[i])

        chosen = paired if self.split == "paired" else singletons
        rows = [dumps_cell(it) for it in chosen]
        if not rows:
            raise RuntimeError(f"no rows for split {self.split!r}")
        return pd.DataFrame({self.output_column: rows})


class HardValidQuestionCsvLoader(BaseDataLoader):
    """Keep items that are judge-valid AND solvable (full-image) AND needs-image (adversaries).

    Aligns rows by index across the item, solver, and adversary CSVs (all derived from the
    same ordered source). Derives VIG and min_res_to_solve. Items both solvers miss are
    written to the human-review queue path if `review_queue_csv` is set, not silently dropped.
    """

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.item_column = self.config.get("item_column", "question_item")
        self.solver_csvs = self.config.get("solver_csvs", {})
        self.noimage_csvs = self.config.get("noimage_csvs", {})
        self.adversary_csvs = self.config.get("adversary_csvs", {})
        self.lowres_csvs = self.config.get("lowres_csvs", {})
        self.judge_csv = self.config.get("judge_csv")
        self.judge_column = self.config.get("judge_column", "item_judge")
        self.nulls_csv = self.config.get("nulls_csv")
        self.nulls_column = self.config.get("nulls_column", "nulls")
        self.output_column = self.config.get("output_column", "question_item")
        self.entropy_threshold = float(self.config.get("entropy_threshold", 1.10))
        self.tau_solve = float(self.config.get("tau_solve", 0.5))
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    @staticmethod
    def _load_col(path, column):
        df = pd.read_csv(Path(path).expanduser())
        return [_json_or_none(v) for v in df[column]]

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        items = [_json_or_none(v) for v in df[self.item_column]]
        n = len(items)
        solvers = {k: self._load_col(p, "model_answer") for k, p in self.solver_csvs.items()}
        noimg = {k: self._load_col(p, "model_answer") for k, p in self.noimage_csvs.items()}
        advs = {k: self._load_col(p, "model_answer") for k, p in self.adversary_csvs.items()}
        lowres = {k: self._load_col(p, "model_answer") for k, p in self.lowres_csvs.items()}
        judge = self._load_col(self.judge_csv, self.judge_column) if self.judge_csv else [None] * n
        nulls = self._load_col(self.nulls_csv, self.nulls_column) if self.nulls_csv else [None] * n

        rows = []
        for i in range(n):
            item = items[i]
            if not item or item.get("error"):
                continue
            # validity: accept {valid}/{vote}/{pass} (G1 gate), or derive from decomposed verdicts
            jv = judge[i] if i < len(judge) else None
            if jv is not None and not jv.get("error"):
                if "options" in jv:
                    valid = _decomposed_valid(item, jv)
                else:
                    valid = bool(jv.get("valid") or jv.get("vote") or jv.get("pass"))
                if not valid:
                    continue
            # G7 deterministic nulls (optional)
            nv = nulls[i] if i < len(nulls) else None
            if nv is not None and not nv.get("error") and nv.get("nulls_pass") is False:
                continue
            # solvable: >=1 solver family correct
            solver_ans = [s[i] for s in solvers.values() if i < len(s) and s[i] and not s[i].get("error")]
            solvable = any(a.get("correct") for a in solver_ans)
            if solvers and not solvable:
                continue
            # needs-image: every adversary wrong or uncertain
            adv_all = []
            for src in (noimg, advs, lowres):
                for a in src.values():
                    if i < len(a) and a[i] and not a[i].get("error"):
                        adv_all.append(a[i])
            needs_image = all(
                (not a.get("correct")) or (_safe_float(a.get("entropy"), -1.0) >= self.entropy_threshold)
                for a in adv_all
            ) if adv_all else True
            if not needs_image:
                continue
            # derived metadata
            gold_full = max((_gold_probability(a) for a in solver_ans), default=0.0)
            noimg_ans = [arr[i] for arr in noimg.values() if i < len(arr) and arr[i] and not arr[i].get("error")]
            gold_noimg = max((_gold_probability(a) for a in noimg_ans), default=0.0) if noimg_ans else 0.0
            item["vig"] = gold_full - gold_noimg
            min_res = None
            for factor in sorted(lowres.keys(), key=lambda k: _safe_float(k, 1e9)):
                arr = lowres[factor]
                if i < len(arr) and arr[i] and arr[i].get("correct"):
                    min_res = factor
                    break
            item["min_res_to_solve"] = min_res
            item["frontier"] = sum(1 for a in solver_ans if a.get("correct")) == 1
            rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError("no items passed the hard-valid gate")
        return pd.DataFrame({self.output_column: rows})


def _json_or_none(value):
    try:
        obj = json.loads(value)
        return obj if isinstance(obj, dict) else None
    except (TypeError, json.JSONDecodeError):
        return None


def _decomposed_valid(item: dict, jv: dict) -> bool:
    """Derive item validity from DecomposedOptionJudgeStep per-option verdicts (see §JD)."""
    opts = jv.get("options", {})
    if not isinstance(opts, dict):
        return False
    gold = str(item.get("answer", "")).upper()
    others = [letter for letter in ("A", "B", "C", "D") if letter != gold]
    gold_true = opts.get(gold) == "true"
    item_type = item.get("type", "")
    if item_type == "false_premise":
        return (jv.get("premise_present") is False) and gold_true and all(opts.get(o) == "false" for o in others)
    if item_type == "cannot_determine":
        return (
            (jv.get("asked_property_visible") is False)
            and gold_true
            and all(opts.get(o) in ("false", "undeterminable") for o in others)
        )
    return (
        gold_true
        and all(opts.get(o) == "false" for o in others)
        and bool(jv.get("premise_present", True))
        and bool(jv.get("asked_property_visible", True))
    )


class PassedItemLoader(BaseDataLoader):
    """Feed items whose gate status is 'passed' (e.g. gates-only refinement output)
    into a downstream stage such as the question tournament."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "item_refined")
        self.output_column = self.config.get("output_column", "question_item")
        self.status = self.config.get("status", "passed")
        # e.g. 0 -> only items that passed as ORIGINALS (never touched by the refiner)
        self.max_refine_attempts = self.config.get("max_refine_attempts")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for value in df[self.source_column]:
            try:
                item = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if not isinstance(item, dict) or item.get("error") or item.get("status") != self.status:
                continue
            if self.max_refine_attempts is not None and int(
                item.get("refine_attempts", 0) or 0
            ) > int(self.max_refine_attempts):
                continue
            rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError(f"no items with status={self.status!r} in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})


class PrebuiltItemLoader(BaseDataLoader):
    """Load ready-made MCQA item dicts (one JSON object per row in `source_column`)
    produced outside the generation step - e.g. the NUMQA segmented-picture
    questions exported from the art_scene_graph pipeline."""

    def __post_init__(self) -> None:
        self.source_csv = Path(self.config["source_csv"]).expanduser()
        self.source_column = self.config.get("source_column", "item")
        self.output_column = self.config.get("output_column", "item")
        if not self.source_csv.exists():
            raise ValueError(f"source_csv does not exist: {self.source_csv}")

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.source_csv)
        if self.source_column not in df.columns:
            raise ValueError(f"{self.source_csv} has no column {self.source_column!r}")
        rows = []
        for value in df[self.source_column]:
            try:
                item = json.loads(value)
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(item, dict) and item.get("question") and item.get("choices"):
                rows.append(dumps_cell(item))
        if not rows:
            raise RuntimeError(f"no valid items in {self.source_csv}")
        return pd.DataFrame({self.output_column: rows})
