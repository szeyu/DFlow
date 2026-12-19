import asyncio
import concurrent.futures
import contextlib
import contextvars
import dataclasses
import difflib
import functools
import os
import sys
import threading
from collections.abc import Callable, Coroutine, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar

from pydantic import BaseModel
from pydantic_ai.models import Model

from dflow._examples import Shown
from dflow._frames import Frame, adapt
from dflow._models import resolve_model
from dflow._prompts import build_jobs
from dflow._rows import RowJob, RowResult, column_cells, field_cells
from dflow._runner import (
    ErrorPolicy,
    MapSpec,
    called_from,
    check_concurrency,
    check_max_retries,
    check_token_budget,
    run_jobs,
)
from dflow._score import Comparison, ModelResult, Score, same
from dflow._usage import Estimate, Meter, Usage

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

FrameT = TypeVar("FrameT", "pd.DataFrame", "pl.DataFrame")
P = ParamSpec("P")
R = TypeVar("R")


def _blocking(
    method: Callable[Concatenate["DFlow", P], Coroutine[Any, Any, R]],
) -> Callable[Concatenate["DFlow", P], R]:
    """The blocking form of an async method: same arguments, same documentation."""

    @functools.wraps(method)
    def run(self: "DFlow", *args: P.args, **kwargs: P.kwargs) -> R:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(method(self, *args, **kwargs))
        # A loop is already running here, as in a Jupyter cell, and it cannot run a second
        # one. The call gets a thread and a loop of its own, and this thread waits for it.
        calling = sys._getframe(1)
        with called_from(calling.f_code.co_filename, calling.f_lineno):
            return _on_its_own_thread(method(self, *args, **kwargs))

    return run


def _on_its_own_thread(call: Coroutine[Any, Any, R]) -> R:
    """Run `call` to the end on a new thread with its own event loop, and wait for it.

    Ctrl-C, or a notebook's stop button, reaches only the waiting thread, so it is passed on:
    the call is cancelled and has wound down before the interrupt is raised here.
    """
    outcome: concurrent.futures.Future[R] = concurrent.futures.Future()
    started = threading.Event()
    stop: list[Callable[[], object]] = []

    async def cancellable() -> R:
        loop, task = asyncio.get_running_loop(), asyncio.current_task()
        assert task is not None
        stop.append(lambda: loop.call_soon_threadsafe(task.cancel))
        started.set()
        return await call

    def work() -> None:
        try:
            outcome.set_result(asyncio.run(cancellable()))
        except BaseException as exc:
            outcome.set_exception(exc)
        finally:
            started.set()

    thread = threading.Thread(
        target=contextvars.copy_context().run, args=(work,), name="dflow", daemon=True
    )
    thread.start()
    try:
        return outcome.result()
    except KeyboardInterrupt:
        started.wait()
        with contextlib.suppress(RuntimeError):  # the loop has already closed
            for cancel in stop:
                cancel()
        thread.join()
        raise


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
        token_budget: Stop sending rows once this object has used this many tokens, input
            and output together, over all its calls. A row that is not sent fails with
            ``TokenBudgetExceeded`` and follows ``on_error``. Calls already in flight when
            the budget is reached still finish and are counted, so the total can end a little
            above it.
        ask_repeats: Rows whose filled-in prompt is exactly the same are sent once per call
            and share the answer. Set this to True to send every row, for example when each
            row should get a different made-up answer to the same prompt.
        batch: Send each call's rows through the provider's batch API. Providers charge
            less for it, typically half, and answers can take from minutes up to a day, so
            the call waits that long. The model must have a batch API. ``concurrency`` does
            not apply, and ``token_budget`` is checked before a batch is sent, not during it.
        api_keys: Optional keys by model-string prefix, e.g. ``{"anthropic": "sk-..."}``, used
            instead of the environment variable for that provider.

    Attributes:
        last_run: Rows and tokens of the most recent call, as a ``Usage``. After a call that
            raised, it covers the rows that finished before the error.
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
        token_budget: int | None = None,
        ask_repeats: bool = False,
        batch: bool = False,
        api_keys: Mapping[str, str] | None = None,
    ) -> None:
        check_concurrency(concurrency)
        check_max_retries(max_retries)
        check_token_budget(token_budget)
        self.model = model
        self.concurrency = concurrency
        self.max_retries = max_retries
        self.cache = Path(cache) if cache is not None else None
        self.progress = progress
        self.token_budget = token_budget
        self.ask_repeats = ask_repeats
        self.batch = batch
        self.api_keys = dict(api_keys or {})
        self.last_run = Usage()
        self._meter = Meter()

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
        web_search: bool | int = False,
        web_fetch: bool = False,
        examples: Any = None,
    ) -> FrameT:
        """Return a copy of ``df`` with ``output_column`` filled by one model call per row.

        ``prompt`` is a template whose ``{placeholders}`` name columns of ``df``. Other text in
        braces, such as JSON, is kept as written, and ``{name:image}`` or ``{name:document}``
        sends that row's file.
        ``output_type`` is anything Pydantic AI accepts as an output type (``str``,
        ``Literal[...]``, ``int``, a pydantic model, ...). ``on_error="null"`` leaves a failed
        row's cell empty; a mistake in the setup (unsupported output type, rejected key, unknown
        model) is raised either way.

        ``web_search=True`` lets the model search the web for each row. A number also caps the
        searches per row, which Claude models support and OpenAI and Gemini models reject.
        ``web_fetch=True`` lets it open pages, such as a link held in a column. Both use the
        provider's own tools, so the model has to support them.

        ``examples`` is a DataFrame of rows you have answered yourself: the prompt's columns plus
        ``output_column`` holding the right answer. The model is shown each one before it
        answers, which often helps more than rewording the prompt. Every example is sent with
        every row, so a handful is the usual number. Examples may carry images or documents;
        those files are then sent again with every row.

        ``map_column`` is the blocking form and works in a notebook too. Inside your own async
        code, use ``await flow.amap_column(...)`` so the event loop is not held up.
        """
        frame = adapt(df)
        shown = Shown(examples, prompt, output_column)
        spec = self._spec(
            output_type=output_type,
            system_prompt=shown.instructions(system_prompt),
            on_error=on_error,
            model=model,
            concurrency=concurrency,
            max_retries=max_retries,
            progress=progress,
            web_search=web_search,
            web_fetch=web_fetch,
        )
        results = await self._run(frame, prompt, spec, shown)
        return frame.with_columns(column_cells(output_column, results))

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
        web_search: bool | int = False,
        web_fetch: bool = False,
        prefix: str = "",
        examples: Any = None,
    ) -> FrameT:
        """Return a copy of ``df`` with one new column per field of the pydantic ``output_type``.

        Column names are the field names, optionally prefixed with ``prefix``. The other
        arguments work as in ``map_column``; ``examples`` needs one column per field, named as
        the new columns will be.

        ``map_columns`` is the blocking form and works in a notebook too. Inside your own async
        code, use ``await flow.amap_columns(...)`` so the event loop is not held up.
        """
        frame = adapt(df)
        if not (isinstance(output_type, type) and issubclass(output_type, BaseModel)):
            raise TypeError(
                "map_columns needs output_type to be a pydantic BaseModel subclass; "
                "use map_column for a single value."
            )
        shown = Shown(
            examples, prompt, {field: prefix + field for field in output_type.model_fields}
        )
        spec = self._spec(
            output_type=output_type,
            system_prompt=shown.instructions(system_prompt),
            on_error=on_error,
            model=model,
            concurrency=concurrency,
            max_retries=max_retries,
            progress=progress,
            web_search=web_search,
            web_fetch=web_fetch,
        )
        return frame.with_columns(
            field_cells(output_type, await self._run(frame, prompt, spec, shown), prefix)
        )

    async def afilter(
        self,
        df: FrameT,
        *,
        prompt: str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        web_search: bool | int = False,
        web_fetch: bool = False,
    ) -> FrameT:
        """Return the rows of ``df`` for which the model answers yes, with no column added.

        ``prompt`` is a yes/no question about the row, such as
        ``"Is this a complaint? {review}"``. With a decision model, put the text in ``prompt``
        and the question in ``system_prompt``. A row that fails under ``on_error="null"`` is
        left out, since nothing said yes to it. The other arguments work as in ``map_column``.

        ``filter`` is the blocking form and works in a notebook too. Inside your own async
        code, use ``await flow.afilter(...)`` so the event loop is not held up.
        """
        frame = adapt(df)
        spec = self._spec(
            output_type=bool,
            system_prompt=system_prompt,
            on_error=on_error,
            model=model,
            concurrency=concurrency,
            max_retries=max_retries,
            progress=progress,
            web_search=web_search,
            web_fetch=web_fetch,
        )
        answers = column_cells("yes", await self._run(frame, prompt, spec))["yes"]
        return frame.keep([answer is True for answer in answers])

    async def aestimate(
        self,
        df: Any,
        *,
        prompt: str,
        output_type: Any = str,
        system_prompt: str | None = None,
        model: Model | str | None = None,
        web_search: bool | int = False,
        web_fetch: bool = False,
        sample: int = 5,
    ) -> Estimate:
        """What running this prompt over all of ``df`` is expected to use.

        It really runs ``sample`` rows, spread evenly over the frame, and scales their tokens
        and cost up to the number of calls the full run would make. Rows that repeat are
        counted once, as in a real run. The sample rows are paid for and count in ``usage``;
        with a ``cache`` their answers are kept, so the full run does not pay for them again.

        The result is as good as the sample is typical: a frame whose rows vary a lot in length
        needs a larger ``sample``. ``estimate`` is the blocking form.
        """
        if sample < 1:
            raise ValueError("sample must be at least 1")
        frame = adapt(df)
        jobs = [job for job in build_jobs(frame, prompt) if isinstance(job, RowJob)]
        if not self.ask_repeats:
            jobs = list({job.key: job for job in reversed(jobs)}.values())[::-1]
        chosen = _spread(jobs, sample)
        spec = dataclasses.replace(
            self._spec(
                output_type=output_type,
                system_prompt=system_prompt,
                on_error="raise",
                model=model,
                concurrency=None,
                max_retries=None,
                progress=False,
                web_search=web_search,
                web_fetch=web_fetch,
            ),
            # The sample is asked now, at the normal price, even on a flow that batches.
            batch=False,
        )
        meter = self._meter.call()
        if chosen:
            await run_jobs(spec, chosen, meter)
        return Estimate.scaled(meter.used, rows=frame.height, calls=len(jobs), sampled=len(chosen))

    async def ascore(
        self,
        df: Any,
        *,
        prompt: str,
        expected: str,
        output_type: Any = str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        web_search: bool | int = False,
        web_fetch: bool = False,
        answer_column: str = "answer",
        examples: Any = None,
    ) -> Score:
        """Check a prompt against rows whose right answer you already know.

        ``expected`` names the column holding your own answers. The prompt is run on every row
        that has one, and the result says how many of the model's answers match yours.
        ``score.misses`` is a DataFrame of the rows it got wrong, with the model's answer in
        ``answer_column``. Rows with an empty expected answer are left out and not sent.

        ``examples`` works as in ``map_column``, with the right answer read from the
        ``expected`` column. Score rows that are not among the examples, or the result flatters
        the prompt.

        Use it to compare prompts or models on the same labelled rows before a full run. Do
        not put the expected column in the prompt. Text is compared without case or outer
        spaces; it suits labels, yes/no and numbers, not free text. ``score`` is the blocking
        form.
        """
        frame = adapt(df)
        if expected not in frame.columns:
            close = difflib.get_close_matches(expected, frame.columns, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"expected={expected!r} is not a column.{hint} Available: {frame.columns}."
            )
        labelled = [value is not None for value in frame.values(expected)]
        scored = adapt(frame.keep(labelled))
        shown = Shown(examples, prompt, expected)
        spec = self._spec(
            output_type=output_type,
            system_prompt=shown.instructions(system_prompt),
            on_error=on_error,
            model=model,
            concurrency=concurrency,
            max_retries=max_retries,
            progress=progress,
            web_search=web_search,
            web_fetch=web_fetch,
        )
        answers = column_cells(answer_column, await self._run(scored, prompt, spec, shown))
        matches = [
            same(want, got)
            for want, got in zip(scored.values(expected), answers[answer_column], strict=True)
        ]
        return Score(
            rows=scored.height,
            matched=sum(matches),
            skipped=frame.height - scored.height,
            misses=adapt(scored.with_columns(answers)).keep([not match for match in matches]),
        )

    async def acompare(
        self,
        df: Any,
        *,
        prompt: str,
        expected: str,
        models: Sequence[Model | str],
        output_type: Any = str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        examples: Any = None,
    ) -> Comparison:
        """Score the same labelled rows on several models, to see which is good enough.

        Each model is scored as ``score`` would, one after another. The result prints as a
        table of matches and cost per model, and ``comparison.results`` holds each model's
        ``Score`` and ``Usage``. Every model is paid for. ``compare`` is the blocking form.
        """
        if not models:
            raise ValueError("models needs at least one model to compare")
        results: list[ModelResult] = []
        for model in models:
            score = await self.ascore(
                df,
                prompt=prompt,
                expected=expected,
                output_type=output_type,
                system_prompt=system_prompt,
                on_error=on_error,
                model=model,
                concurrency=concurrency,
                max_retries=max_retries,
                progress=progress,
                examples=examples,
            )
            name = model if isinstance(model, str) else model.model_id
            results.append(ModelResult(name, score, self.last_run))
        return Comparison(results)

    map_column = _blocking(amap_column)
    map_columns = _blocking(amap_columns)
    filter = _blocking(afilter)
    estimate = _blocking(aestimate)
    score = _blocking(ascore)
    compare = _blocking(acompare)

    def preview(self, df: Any, *, prompt: str, n: int = 3) -> list[str]:
        """The prompts the first ``n`` rows would send, without calling a model.

        Use it to check a prompt before paying for a run. An image is shown as a short
        ``<image ...>`` tag, and a row whose cell cannot be used shows the reason.
        """
        return [
            job.key if isinstance(job, RowJob) else f"<row {job.index} cannot be sent: {job.error}>"
            for job in build_jobs(adapt(df), prompt, limit=n)
        ]

    def _spec(
        self,
        *,
        output_type: Any,
        system_prompt: str | None,
        on_error: ErrorPolicy,
        model: Model | str | None,
        concurrency: int | None,
        max_retries: int | None,
        progress: bool | None,
        web_search: bool | int,
        web_fetch: bool,
    ) -> MapSpec:
        """One call's settings, with this instance's defaults filled in. MapSpec checks them."""
        return MapSpec(
            model=resolve_model(model if model is not None else self.model, self.api_keys),
            system_prompt=system_prompt,
            output_type=output_type,
            concurrency=concurrency if concurrency is not None else self.concurrency,
            max_retries=max_retries if max_retries is not None else self.max_retries,
            on_error=on_error,
            cache=self.cache,
            token_budget=self.token_budget,
            ask_repeats=self.ask_repeats,
            batch=self.batch,
            progress=progress if progress is not None else self.progress,
            web_search=web_search,
            web_fetch=web_fetch,
        )

    @property
    def usage(self) -> Usage:
        return self._meter.total

    async def _run(
        self, frame: Frame, prompt: str, spec: MapSpec, shown: Shown | None = None
    ) -> list[RowResult]:
        jobs = build_jobs(frame, prompt)
        meter = self._meter.call()
        try:
            return await run_jobs(spec, shown.lead(jobs) if shown else jobs, meter)
        finally:
            self.last_run = meter.used


def _spread(jobs: list[RowJob], count: int) -> list[RowJob]:
    """Up to `count` jobs taken at even steps from first to last."""
    if len(jobs) <= count:
        return jobs
    if count == 1:
        return jobs[:1]
    step = (len(jobs) - 1) / (count - 1)
    return [jobs[round(position * step)] for position in range(count)]
