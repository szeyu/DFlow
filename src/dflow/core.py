import asyncio
import os
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, get_args

from pydantic import BaseModel
from pydantic_ai.models import Model

from dflow._frames import Frame, adapt
from dflow._models import resolve_model
from dflow._outputs import column_cells, field_cells
from dflow._prompts import build_jobs
from dflow._runner import ErrorPolicy, Failed, MapSpec, RowResult, run_jobs
from dflow._usage import Usage, summarise

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

FrameT = TypeVar("FrameT", "pd.DataFrame", "pl.DataFrame")


class DFlow:
    """Add LLM-generated columns to a pandas or polars DataFrame, one model call per row.

    Args:
        model: A Pydantic AI model string such as ``"openai:gpt-6-luna"``, or a Pydantic AI
            ``Model`` object. API keys are read from the provider's usual environment variable.
        concurrency: Maximum number of model calls in flight at once. Each call can override it.
        max_retries: How many times a row is tried again after a rate-limit, overload, server or
            connection error, waiting between tries. 0 turns retrying off. Each call can
            override it.
        cache: Path of a file to keep answers in. A row whose model, system prompt, output
            type and rendered prompt match a stored answer is not sent again, so an interrupted
            run can be rerun and only the missing rows are asked. Off by default.
        progress: Show how many rows are finished while a call runs: a tqdm bar when tqdm is
            installed, plain lines on stderr otherwise. Each call can override it.
        api_keys: Optional keys by model-string prefix, e.g. ``{"anthropic": "sk-..."}``, used
            instead of the environment variable for that provider.

    Attributes:
        last_run: Rows and tokens of the most recent call, as a ``Usage``.
        usage: The same, added up over every call made with this object.
    """

    def __init__(
        self,
        model: Model | str,
        *,
        concurrency: int = 8,
        max_retries: int = 3,
        cache: str | os.PathLike[str] | None = None,
        progress: bool = False,
        api_keys: Mapping[str, str] | None = None,
    ) -> None:
        _check_concurrency(concurrency)
        _check_max_retries(max_retries)
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.cache = Path(cache) if cache is not None else None
        self.progress = progress
        self.api_keys = dict(api_keys or {})
        self.last_run = Usage()
        self.usage = Usage()

    def map_column(
        self,
        df: FrameT,
        *,
        prompt: str,
        output_column: str,
        output_type: Any = str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
    ) -> FrameT:
        """Return a copy of ``df`` with ``output_column`` filled by one model call per row.

        ``prompt`` is a template whose ``{placeholders}`` name columns of ``df``. Other text in
        braces, such as JSON, is kept as written.
        ``output_type`` is anything Pydantic AI accepts as an output type (``str``,
        ``Literal[...]``, ``int``, a pydantic model, ...). ``on_error="null"`` leaves a failed
        row's cell empty; a mistake in the setup (unsupported output type, rejected key, unknown
        model) is raised either way. Use ``amap_column`` inside a running event loop such as a
        Jupyter notebook.
        """
        _refuse_running_loop("amap_column")
        return asyncio.run(
            self.amap_column(
                df,
                prompt=prompt,
                output_column=output_column,
                output_type=output_type,
                system_prompt=system_prompt,
                on_error=on_error,
                model=model,
                concurrency=concurrency,
                max_retries=max_retries,
                progress=progress,
            )
        )

    def map_columns(
        self,
        df: FrameT,
        *,
        prompt: str,
        output_type: type[BaseModel],
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        prefix: str = "",
    ) -> FrameT:
        """Return a copy of ``df`` with one new column per field of the pydantic ``output_type``.

        Column names are the field names, optionally prefixed with ``prefix``.
        """
        _refuse_running_loop("amap_columns")
        return asyncio.run(
            self.amap_columns(
                df,
                prompt=prompt,
                output_type=output_type,
                system_prompt=system_prompt,
                on_error=on_error,
                model=model,
                concurrency=concurrency,
                max_retries=max_retries,
                progress=progress,
                prefix=prefix,
            )
        )

    async def amap_column(
        self,
        df: FrameT,
        *,
        prompt: str,
        output_column: str,
        output_type: Any = str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
    ) -> FrameT:
        """Async version of ``map_column``, for notebooks and other running event loops."""
        frame = adapt(df)
        spec = self._spec(
            prompt, output_type, system_prompt, on_error, model, concurrency, max_retries, progress
        )
        return frame.with_columns(column_cells(output_column, await self._run(frame, spec)))

    async def amap_columns(
        self,
        df: FrameT,
        *,
        prompt: str,
        output_type: type[BaseModel],
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        prefix: str = "",
    ) -> FrameT:
        """Async version of ``map_columns``, for notebooks and other running event loops."""
        frame = adapt(df)
        if not (isinstance(output_type, type) and issubclass(output_type, BaseModel)):
            raise TypeError(
                "map_columns needs output_type to be a pydantic BaseModel subclass; "
                "use map_column for a single value."
            )
        spec = self._spec(
            prompt, output_type, system_prompt, on_error, model, concurrency, max_retries, progress
        )
        return frame.with_columns(field_cells(output_type, await self._run(frame, spec), prefix))

    def _spec(
        self,
        prompt: str,
        output_type: Any,
        system_prompt: str | None,
        on_error: ErrorPolicy,
        model: Model | str | None,
        concurrency: int | None,
        max_retries: int | None,
        progress: bool | None,
    ) -> MapSpec:
        """Check one call's settings and fill in this instance's defaults."""
        if on_error not in get_args(ErrorPolicy):
            raise ValueError(f"on_error must be 'raise' or 'null', got {on_error!r}")
        if concurrency is not None:
            _check_concurrency(concurrency)
        if max_retries is not None:
            _check_max_retries(max_retries)
        return MapSpec(
            prompt=prompt,
            model=resolve_model(model if model is not None else self.model, self.api_keys),
            system_prompt=system_prompt,
            output_type=output_type,
            concurrency=concurrency if concurrency is not None else self.concurrency,
            max_retries=max_retries if max_retries is not None else self.max_retries,
            on_error=on_error,
            cache=self.cache,
            progress=progress if progress is not None else self.progress,
        )

    async def _run(self, frame: Frame, spec: MapSpec) -> list[RowResult]:
        results = await run_jobs(spec, build_jobs(frame, spec.prompt))
        self.last_run = summarise(results)
        self.usage += self.last_run
        _warn_failures(results)
        return results


def _check_concurrency(concurrency: int) -> None:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")


def _check_max_retries(max_retries: int) -> None:
    if max_retries < 0:
        raise ValueError("max_retries must be 0 or more")


def _refuse_running_loop(async_name: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"This sync DFlow method was called inside a running event loop (for example a Jupyter "
        f"notebook). Use the async variant instead: `await flow.{async_name}(...)`."
    )


def _warn_failures(results: list[RowResult]) -> None:
    failed = [r for r in results if isinstance(r, Failed)]
    if failed:
        first = failed[0]
        warnings.warn(
            f"{len(failed)} of {len(results)} rows failed and were left empty; "
            f"first failure at row {first.index}: {first.error!r}",
            RuntimeWarning,
            stacklevel=4,
        )
