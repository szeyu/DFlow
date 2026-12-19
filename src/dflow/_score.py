"""How a model's answers compare with answers you wrote yourself."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from dflow._usage import Usage, dollars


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

    @property
    def short(self) -> str:
        return f"{self.matched:,} of {self.rows:,} ({self.accuracy:.0%})"


@dataclass(frozen=True)
class ModelResult:
    """How one model did in a comparison."""

    model: str
    score: Score
    usage: Usage
    """What scoring this model used; its `cost` is None when the price is not known."""


@dataclass(frozen=True)
class Comparison:
    """The same labelled rows scored on several models, in the order the models were given."""

    results: list[ModelResult]

    def __str__(self) -> str:
        rows = [("model", "match", "cost")] + [
            (result.model, result.score.short, _spent(result.usage)) for result in self.results
        ]
        widths = [max(len(row[column]) for row in rows) for column in range(2)]
        return "\n".join(
            f"{model:<{widths[0]}}  {match:<{widths[1]}}  {cost}" for model, match, cost in rows
        )


def _spent(usage: Usage) -> str:
    if usage.rows and usage.from_cache == usage.rows:
        return "from cache"
    if usage.cost is not None:
        return f"${dollars(usage.cost)}"
    return f"{usage.input_tokens + usage.output_tokens:,} tokens"


def same(expected: object, answer: object) -> bool:
    """Whether an answer is the expected one. Text is compared without case or outer spaces,
    so 'Positive ' written by hand still matches 'positive'."""
    return _plain(expected) == _plain(answer)


def _plain(value: object) -> object:
    if isinstance(value, Enum):
        value = value.value
    return value.strip().casefold() if isinstance(value, str) else value
