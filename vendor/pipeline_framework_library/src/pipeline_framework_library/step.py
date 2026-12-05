"""Step wrapper: loads the user's BaseStep class, instantiates it, and runs it
with length and type assertions on entry and exit.
"""
from .base import BaseStep
from .config import GlobalConfig, StepConfig
from .loader import load_class


class Step:
    def __init__(self, config: StepConfig, global_config: GlobalConfig) -> None:
        self.config = config
        self.global_config = global_config

        cls = load_class(config.class_path)
        if not issubclass(cls, BaseStep):
            raise TypeError(
                f"Step '{config.name}': {config.class_path} is not a subclass of BaseStep"
            )

        self.implementation = cls(
            api_base_url=global_config.api_base_url,
            model=global_config.model,
            n_retries=global_config.n_retries,
            config=config.config,
        )

    def execute(self, column: list) -> list:
        if not column:
            raise ValueError(f"Step '{self.config.name}': input column is empty")
        if not all(isinstance(v, str) for v in column):
            raise TypeError(f"Step '{self.config.name}': all input cells must be strings")

        result = self.implementation.run_batch(column)

        if not isinstance(result, list):
            raise TypeError(
                f"Step '{self.config.name}' ({self.config.class_path}): "
                f"run_batch must return a list, got {type(result).__name__}"
            )
        if len(result) != len(column):
            raise ValueError(
                f"Step '{self.config.name}' ({self.config.class_path}): "
                f"run_batch returned {len(result)} results for {len(column)} inputs"
            )
        for i, v in enumerate(result):
            if not isinstance(v, str):
                raise TypeError(
                    f"Step '{self.config.name}' ({self.config.class_path}): "
                    f"output cell at index {i} is not a string (got {type(v).__name__})"
                )
        return result
