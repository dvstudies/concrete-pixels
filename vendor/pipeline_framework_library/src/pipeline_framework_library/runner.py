"""PipelineRunner: runs the data loader, validates the column graph,
executes every step, computes aggregations, writes CSV + summary.

Two phases: __init__ (setup; everything that can fail without touching data
fails here) and run() (mechanical execution).
"""
import json
import os

import pandas as pd

from .base import BaseDataLoader
from .config import PipelineConfig
from .loader import load_class
from .step import Step
from .template import resolve_template

_AGGREGATIONS = {
    "mean": lambda s: float(s.mean()),
    "sum": lambda s: float(s.sum()),
    "max": lambda s: float(s.max()),
    "min": lambda s: float(s.min()),
    "count": lambda s: int(s.count()),
}


def _is_error_cell(v) -> bool:
    if not isinstance(v, str):
        return False
    try:
        d = json.loads(v)
    except (json.JSONDecodeError, ValueError):
        return False
    return isinstance(d, dict) and "error" in d


class PipelineRunner:
    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self.summary: dict = {}

        # Phase 1: run the data loader.
        gc = config.global_config
        loader_cls = load_class(gc.data_loader.class_path)
        if not issubclass(loader_cls, BaseDataLoader):
            raise TypeError(
                f"{gc.data_loader.class_path} is not a subclass of BaseDataLoader"
            )
        loader = loader_cls(config=gc.data_loader.config)
        df = loader.load()
        if not isinstance(df, pd.DataFrame) or len(df) == 0:
            raise RuntimeError(
                f"Data loader '{gc.data_loader.class_path}' returned an empty or invalid dataframe"
            )
        if len(df.columns) != 1:
            raise RuntimeError(
                f"Data loader must return exactly one column; got {list(df.columns)}"
            )

        # Phase 2: validate column graph by walking steps in order.
        known = set(df.columns)
        for s in config.steps:
            for col in s.input_columns:
                if col not in known:
                    raise ValueError(
                        f"Step '{s.name}' references column '{col}' which doesn't exist yet. "
                        f"Known columns at this point: {sorted(known)}"
                    )
            if s.output_column in known:
                raise ValueError(
                    f"Step '{s.name}' would write to '{s.output_column}' which already exists"
                )
            known.add(s.output_column)

        # Phase 3: instantiate every step.
        self.steps = [Step(s, gc) for s in config.steps]
        self.df = df

    def run(self, force: bool = False) -> None:
        output_path = self.config.global_config.output_csv
        if os.path.exists(output_path) and not force:
            raise FileExistsError(
                f"Output file '{output_path}' already exists. Use --force to overwrite."
            )

        for step in self.steps:
            cfg = step.config
            input_column = resolve_template(cfg.template, self.df, cfg.input_columns)
            new_column = step.execute(input_column)
            self.df[cfg.output_column] = new_column

            if cfg.aggregation is not None:
                numeric = []
                for v in new_column:
                    if _is_error_cell(v):
                        continue
                    try:
                        numeric.append(float(v))
                    except (ValueError, TypeError):
                        continue
                if numeric:
                    self.summary[cfg.name] = _AGGREGATIONS[cfg.aggregation](
                        pd.Series(numeric)
                    )

        self.df.to_csv(output_path, index=False)

        if self.summary:
            summary_path = output_path + ".summary.json"
            with open(summary_path, "w") as f:
                json.dump(self.summary, f, indent=2)

        n_errors = sum(
            1 for col in self.df.columns for v in self.df[col] if _is_error_cell(v)
        )
        if n_errors:
            print(
                f"{n_errors} cells contain error JSON: inspect '{output_path}' with json.loads"
            )
