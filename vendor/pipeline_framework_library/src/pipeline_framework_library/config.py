"""Config dataclasses with validation in __post_init__.

Parses a JSON file into a validated PipelineConfig. Every dataclass fails loudly
on construction if anything is malformed: no silent defaults, no partial state.
"""
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

VALID_AGGREGATIONS = {"mean", "sum", "max", "min", "count"}

_PLACEHOLDER_RE = re.compile(r"\{([a-zA-Z_]\w*)(?:\.([a-zA-Z_]\w*))?\}")


def _check_str(field_name: str, value: Any, where: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(
            f"{where}: '{field_name}' must be a non-empty string, got {value!r}"
        )


def _check_class_path(value: Any, where: str) -> None:
    _check_str("class_path", value, where)
    if "." not in value:
        raise ValueError(
            f"{where}: 'class_path' must contain at least one dot, got {value!r}"
        )


@dataclass
class LoaderConfig:
    class_path: str
    config: dict

    def __post_init__(self) -> None:
        _check_class_path(self.class_path, "LoaderConfig")
        if not isinstance(self.config, dict):
            raise ValueError(
                f"LoaderConfig: 'config' must be a dict, got {type(self.config).__name__}"
            )


@dataclass
class GlobalConfig:
    data_loader: LoaderConfig
    output_csv: str
    api_base_url: str
    model: str
    n_retries: int

    def __post_init__(self) -> None:
        if not isinstance(self.data_loader, LoaderConfig):
            raise ValueError("GlobalConfig: 'data_loader' must be a LoaderConfig")
        _check_str("output_csv", self.output_csv, "GlobalConfig")
        _check_str("api_base_url", self.api_base_url, "GlobalConfig")
        _check_str("model", self.model, "GlobalConfig")
        if not isinstance(self.n_retries, int) or self.n_retries < 1:
            raise ValueError(
                f"GlobalConfig: 'n_retries' must be int >= 1, got {self.n_retries!r}"
            )


@dataclass
class StepConfig:
    name: str
    input_columns: list
    template: str
    output_column: str
    class_path: str
    config: dict
    working_column: bool = False
    aggregation: Optional[str] = None

    def __post_init__(self) -> None:
        ctx = f"StepConfig(name={self.name!r})"
        _check_str("name", self.name, "StepConfig")
        if not isinstance(self.input_columns, list) or not self.input_columns:
            raise ValueError(f"{ctx}: 'input_columns' must be a non-empty list")
        if len(set(self.input_columns)) != len(self.input_columns):
            raise ValueError(f"{ctx}: 'input_columns' has duplicates")
        for col in self.input_columns:
            _check_str("input_columns[*]", col, ctx)
        _check_str("template", self.template, ctx)

        referenced = {m.group(1) for m in _PLACEHOLDER_RE.finditer(self.template)}
        declared = set(self.input_columns)
        if referenced != declared:
            extra = referenced - declared
            missing = declared - referenced
            raise ValueError(
                f"{ctx}: template placeholders don't match input_columns "
                f"(extra={sorted(extra)}, missing={sorted(missing)})"
            )

        _check_str("output_column", self.output_column, ctx)
        if self.output_column in self.input_columns:
            raise ValueError(f"{ctx}: 'output_column' must not be one of input_columns")
        if not isinstance(self.working_column, bool):
            raise ValueError(f"{ctx}: 'working_column' must be a bool")
        _check_class_path(self.class_path, ctx)
        if not isinstance(self.config, dict):
            raise ValueError(f"{ctx}: 'config' must be a dict")
        if self.aggregation is not None and self.aggregation not in VALID_AGGREGATIONS:
            raise ValueError(
                f"{ctx}: 'aggregation' must be one of {sorted(VALID_AGGREGATIONS)}, "
                f"got {self.aggregation!r}"
            )


@dataclass
class PipelineConfig:
    global_config: GlobalConfig
    steps: list

    def __post_init__(self) -> None:
        if not isinstance(self.global_config, GlobalConfig):
            raise ValueError("PipelineConfig: 'global_config' must be a GlobalConfig")
        if not isinstance(self.steps, list) or not self.steps:
            raise ValueError("PipelineConfig: 'steps' must be a non-empty list")
        seen = set()
        for s in self.steps:
            if not isinstance(s, StepConfig):
                raise ValueError("PipelineConfig: every step must be a StepConfig")
            if s.output_column in seen:
                raise ValueError(
                    f"PipelineConfig: duplicate output_column {s.output_column!r}"
                )
            seen.add(s.output_column)


_RESERVED_STEP_FIELDS = {
    "name",
    "input_columns",
    "template",
    "output_column",
    "working_column",
    "class",
    "aggregation",
}


def _parse_step(d: dict) -> StepConfig:
    if "class" not in d:
        raise ValueError(f"Step missing 'class' field: name={d.get('name')!r}")
    framework_kwargs = {
        "name": d.get("name"),
        "input_columns": d.get("input_columns"),
        "template": d.get("template"),
        "output_column": d.get("output_column"),
        "class_path": d["class"],
        "working_column": d.get("working_column", False),
        "aggregation": d.get("aggregation"),
    }
    config = {k: v for k, v in d.items() if k not in _RESERVED_STEP_FIELDS}
    return StepConfig(config=config, **framework_kwargs)


def _parse_loader(d: dict) -> LoaderConfig:
    if "class" not in d:
        raise ValueError("data_loader missing 'class' field")
    config = {k: v for k, v in d.items() if k != "class"}
    return LoaderConfig(class_path=d["class"], config=config)


def load_config(path: str) -> PipelineConfig:
    """Parse and fully validate a pipeline config JSON file."""
    with open(path) as f:
        raw = json.load(f)
    g = raw["global"]
    global_config = GlobalConfig(
        data_loader=_parse_loader(g["data_loader"]),
        output_csv=g["output_csv"],
        api_base_url=g["api_base_url"],
        model=g["model"],
        n_retries=g["n_retries"],
    )
    steps = [_parse_step(s) for s in raw["steps"]]
    return PipelineConfig(global_config=global_config, steps=steps)
