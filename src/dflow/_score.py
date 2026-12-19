"""How a model's answers compare with answers you wrote yourself."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class Score:
    """The result of checking a prompt against rows whose right answer you already know."""

    rows: int
    """Rows that had an expected answer and were scored."""
    matched: int
    """Rows where the model's answer was the expected one."""
    skipped: int = 0
    """Rows left out because their expected answer was empty."""
    misses: Any = field(default=None, compare=False, repr=False)
    """A DataFrame of the rows the model got wrong: the original columns plus its answer."""

    @property
    def accuracy(self) -> float:
        """The share of scored rows that matched, from 0 to 1."""
        return self.matched / self.rows if self.rows else 0.0

    def __str__(self) -> str:
        left_out = (
            f", {self.skipped:,} {'row' if self.skipped == 1 else 'rows'} "
            "without an expected answer left out"
            if self.skipped
            else ""
        )
        return f"{self.matched:,} of {self.rows:,} match ({self.accuracy:.0%}){left_out}"


def same(expected: object, answer: object) -> bool:
    """Whether an answer is the expected one. Text is compared without case or outer spaces,
    so 'Positive ' written by hand still matches 'positive'."""
    return _plain(expected) == _plain(answer)


def _plain(value: object) -> object:
    if isinstance(value, Enum):
        value = value.value
    return value.strip().casefold() if isinstance(value, str) else value
