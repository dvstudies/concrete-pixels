"""Abstract base classes for the framework's two extension points.

Every user-written step subclasses BaseStep. Every user-written loader
subclasses BaseDataLoader. Both validate their config in __post_init__,
which runs automatically after __init__.
"""
from abc import ABC, abstractmethod
from typing import Iterable

import pandas as pd


class BaseDataLoader(ABC):
    """Produces the initial dataframe. Runs once, before any step.

    Must return a non-empty DataFrame with exactly one column whose name
    matches `config['output_column']`. Every cell in that column must be
    a JSON string carrying the row's content and provenance.
    """

    def __init__(self, config: dict) -> None:
        self.config = config
        self.__post_init__()

    def __post_init__(self) -> None:
        """Subclasses validate their config here. Override; called after __init__."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        ...


class BaseStep(ABC):
    """A processing step. Receives a column of strings, returns a column of strings.

    The framework injects api_base_url, model, n_retries from GlobalConfig plus
    the step-specific `config` dict (everything non-reserved from the step's JSON).
    """

    def __init__(
        self, api_base_url: str, model: str, n_retries: int, config: dict
    ) -> None:
        self.api_base_url = api_base_url
        self.model = model
        self.n_retries = n_retries
        self.config = config
        self.__post_init__()

    def __post_init__(self) -> None:
        """Subclasses validate their config here. Override; called after __init__."""

    @abstractmethod
    def run_batch(self, values: Iterable[str]) -> list:
        ...
