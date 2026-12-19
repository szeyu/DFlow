"""Turn row results into the new columns' cells."""

from collections.abc import Callable
from operator import attrgetter
from typing import Any

from pydantic import BaseModel

from dflow._runner import Answered, Failed, RowResult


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
