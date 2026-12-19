"""A row's way through a call: the job that goes in, the result that comes out, and the cells
that results become."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from operator import attrgetter
from typing import Any

from pydantic import BaseModel
from pydantic_ai import UserContent


@dataclass(frozen=True)
class RowJob:
    index: int
    """Row position in the DataFrame, not its index label, so duplicate labels are safe."""
    prompt: str | Callable[[], Sequence[UserContent]]
    """The text to send, or a function that builds text and files when the row is sent."""
    key: str
    """The question as text, with each file named by its identity. Two jobs with the same key
    ask the same thing."""


@dataclass(frozen=True)
class Answered:
    index: int
    value: Any
    input_tokens: int = 0
    output_tokens: int = 0
    from_cache: bool = False
    cost: Decimal | None = None
    """What the call cost in US dollars, when the model's price is known."""
    repeated: bool = False
    """True when an earlier row in the same call asked the same thing and this is its answer."""


@dataclass(frozen=True)
class Failed:
    """A row with no answer: its cell could not be used, or the model call failed."""

    index: int
    error: Exception


RowResult = Answered | Failed


def column_cells(column: str, results: list[RowResult]) -> dict[str, list[Any]]:
    return {column: _cells(results, lambda value: value)}


def field_cells(
    model: type[BaseModel], results: list[RowResult], prefix: str
) -> dict[str, list[Any]]:
    return {prefix + field: _cells(results, attrgetter(field)) for field in model.model_fields}


def _cells(results: list[RowResult], read: Callable[[Any], Any]) -> list[Any]:
    """One cell per row position: the answer read with `read`, or None where the row failed."""
    cells: list[Any] = [None] * len(results)
    for result in results:
        match result:
            case Answered(index=position, value=value):
                cells[position] = read(value)
            case Failed():
                pass
    return cells
