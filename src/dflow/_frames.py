"""The DataFrame seam: the few things DFlow needs from a frame, for pandas and for polars.

Everything else in the package works on a `Frame` and never imports a DataFrame library. A
missing cell is always `None` on this side of the seam, whatever the library calls it.
"""

from typing import Any, Protocol

import pandas as pd


class Frame(Protocol):
    @property
    def columns(self) -> list[str]:
        """Column names, as text."""
        ...

    @property
    def height(self) -> int:
        """Number of rows."""
        ...

    def values(self, column: str) -> list[object]:
        """One column's values as Python objects, with every missing cell as None."""
        ...

    def with_columns(self, new: dict[str, list[Any]]) -> Any:
        """A new native DataFrame with these columns added; the wrapped frame is not changed."""
        ...

    def keep(self, rows: list[bool]) -> Any:
        """A new native DataFrame holding only the rows marked True, in their original order."""
        ...


class PandasFrame:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df
        self._by_name = {str(c): c for c in df.columns}

    @property
    def columns(self) -> list[str]:
        return list(self._by_name)

    @property
    def height(self) -> int:
        return len(self._df)

    def values(self, column: str) -> list[object]:
        return [None if _is_missing(v) else v for v in self._df[self._by_name[column]].tolist()]

    def with_columns(self, new: dict[str, list[Any]]) -> pd.DataFrame:
        out = self._df.copy()
        for name, cells in new.items():
            out[name] = pd.Series(cells, index=self._df.index)
        return out

    def keep(self, rows: list[bool]) -> pd.DataFrame:
        return self._df.loc[pd.Series(rows, index=self._df.index, dtype=bool)].copy()


class PolarsFrame:
    def __init__(self, df: Any) -> None:
        self._df = df

    @property
    def columns(self) -> list[str]:
        return list(self._df.columns)

    @property
    def height(self) -> int:
        return self._df.height

    def values(self, column: str) -> list[object]:
        return [None if _is_missing(v) else v for v in self._df[column].to_list()]

    def with_columns(self, new: dict[str, list[Any]]) -> Any:
        import polars as pl

        # strict=False lets a column hold answers next to the None of a failed row.
        return self._df.with_columns(
            [pl.Series(name, cells, strict=False) for name, cells in new.items()]
        )

    def keep(self, rows: list[bool]) -> Any:
        import polars as pl

        return self._df.filter(pl.Series(rows, dtype=pl.Boolean))


def adapt(df: object) -> Frame:
    """Wrap a pandas or polars DataFrame, or raise TypeError naming what is supported."""
    if isinstance(df, pd.DataFrame):
        return PandasFrame(df)
    module = type(df).__module__.split(".")[0]
    kind = type(df).__name__
    if module == "polars" and kind == "DataFrame":
        return PolarsFrame(df)
    if module == "polars" and kind == "LazyFrame":
        raise TypeError("DFlow needs the rows of a polars LazyFrame: call .collect() on it first.")
    raise TypeError(f"DFlow works on a pandas or polars DataFrame, got {type(df).__name__}.")


def _is_missing(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float) and value != value
