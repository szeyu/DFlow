import pandas as pd
from pydantic import BaseModel

from dflow._runner import RowResult


def attach_column(df: pd.DataFrame, column: str, results: list[RowResult]) -> pd.DataFrame:
    out = df.copy()
    out[column] = pd.Series(_values_by_position(results, len(df)), index=df.index)
    return out


def attach_fields(
    df: pd.DataFrame, model: type[BaseModel], results: list[RowResult], prefix: str
) -> pd.DataFrame:
    out = df.copy()
    values = _values_by_position(results, len(df))
    for field in model.model_fields:
        column = [getattr(v, field) if v is not None else None for v in values]
        out[prefix + field] = pd.Series(column, index=df.index)
    return out


def _values_by_position(results: list[RowResult], length: int) -> list[object]:
    values: list[object] = [None] * length
    for result in results:
        values[result.index] = result.value
    return values
