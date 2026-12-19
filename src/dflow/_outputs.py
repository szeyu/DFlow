from collections.abc import Callable
from operator import attrgetter
from typing import Any

import pandas as pd
from pydantic import BaseModel

from dflow._runner import Answered, Failed, RowResult


def attach_column(df: pd.DataFrame, column: str, results: list[RowResult]) -> pd.DataFrame:
    out = df.copy()
    out[column] = pd.Series(_cells(results, len(df), lambda value: value), index=df.index)
    return out


def attach_fields(
    df: pd.DataFrame, model: type[BaseModel], results: list[RowResult], prefix: str
) -> pd.DataFrame:
    out = df.copy()
    for field in model.model_fields:
        cells = _cells(results, len(df), attrgetter(field))
        out[prefix + field] = pd.Series(cells, index=df.index)
    return out


def _cells(results: list[RowResult], length: int, read: Callable[[Any], Any]) -> list[Any]:
    """One cell per row position: the answer read with `read`, or None where the row failed."""
    cells: list[Any] = [None] * length
    for result in results:
        match result:
            case Answered(index=position, value=value):
                cells[position] = read(value)
            case Failed():
                pass
    return cells
