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
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Concatenate, ParamSpec, TypeVar

from pydantic import BaseModel
from pydantic_ai.models import Model

from dflow._examples import Shown
from dflow._frames import Frame, adapt
from dflow._models import resolve_model
from dflow._prompts import build_jobs
from dflow._rows import Failed, RowJob, RowResult, column_cells, field_cells
from dflow._runner import (
    ErrorPolicy,
    MapSpec,
    Planned,
    called_from,
    check_concurrency,
    check_max_retries,
    check_token_budget,
    plan,
    run,
    to_send,
)
from dflow._score import Comparison, ModelResult, Score, same
from dflow._usage import Estimate, Meter, Usage

if TYPE_CHECKING:
    import pandas as pd
    import polars as pl

FrameT = TypeVar("FrameT", "pd.DataFrame", "pl.DataFrame")
P = ParamSpec("P")
R = TypeVar("R")
T = TypeVar("T")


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
    waiting = asyncio.current_task()
    cancelled_before = waiting.cancelling() if waiting is not None else 0
    try:
        while True:
            try:
                return outcome.result(timeout=0.1)
            except concurrent.futures.TimeoutError:
                # Under asyncio.run, Ctrl-C does not raise here: it marks the waiting task as
                # cancelled, and this thread would never hear of it while it blocks the loop.
                # A cancellation from before this call, such as an expired timeout, is not one.
                if waiting is not None and waiting.cancelling() > cancelled_before:
                    raise KeyboardInterrupt from None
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
        options = _Options(
            system_prompt,
            on_error,
            model,
            concurrency,
            max_retries,
            progress,
            web_search,
            web_fetch,
            examples,
        )
        results, _ = await self._ask(frame, prompt, output_type, output_column, options)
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
        if not _is_model(output_type):
            raise TypeError(
                "map_columns needs output_type to be a pydantic BaseModel subclass; "
                "use map_column for a single value."
            )
        options = _Options(
            system_prompt,
            on_error,
            model,
            concurrency,
            max_retries,
            progress,
            web_search,
            web_fetch,
            examples,
        )
        answers = _field_columns(output_type, prefix)
        results, _ = await self._ask(frame, prompt, output_type, answers, options)
        return frame.with_columns(field_cells(output_type, results, prefix))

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
        options = _Options(
            system_prompt,
            on_error,
            model,
            concurrency,
            max_retries,
            progress,
            web_search,
            web_fetch,
            None,
        )
        results, _ = await self._ask(frame, prompt, bool, None, options)
        return frame.keep([said_yes is True for said_yes in column_cells("keep", results)["keep"]])

    async def aestimate(
        self,
        df: Any,
        *,
        prompt: str,
        output_type: Any = str,
        system_prompt: str | None = None,
        on_error: ErrorPolicy = "raise",
        model: Model | str | None = None,
        concurrency: int | None = None,
        max_retries: int | None = None,
        progress: bool | None = None,
        web_search: bool | int = False,
        web_fetch: bool = False,
        output_column: str | None = None,
        prefix: str = "",
        examples: Any = None,
        sample: int = 5,
    ) -> Estimate:
        """What running this prompt over all of ``df`` is expected to use.

        It really runs ``sample`` rows, spread evenly over the frame, and scales their tokens
        and cost up to the number of calls the full run would make. Rows that repeat are
        counted once, as in a real run. The sample rows are paid for and count in ``usage``;
        with a ``cache`` their answers are kept, so the full run does not pay for them again.

        Pass the same arguments as the call you are estimating, ``output_column`` and
        ``examples`` included, so the sample is asked exactly as the full run will ask it.
        Rows whose answer is already in the ``cache`` are left out: the estimate is what is
        still to be paid. On a flow with ``batch=True`` the sample is priced at the normal
        rate, so the real run should cost about half the estimate.

        The result is as good as the sample is typical: a frame whose rows vary a lot in length
        needs a larger ``sample``. ``estimate`` is the blocking form.
        """
        if sample < 1:
            raise ValueError("sample must be at least 1")
        frame = adapt(df)
        options = _Options(
            system_prompt,
            on_error,
            model,
            concurrency,
            max_retries,
            progress,
            web_search,
            web_fetch,
            examples,
        )
        answers = output_column
        if answers is None and _is_model(output_type):
            answers = _field_columns(output_type, prefix)
        spec, jobs = self._prepare(frame, prompt, output_type, answers, options)
        left = to_send(spec, plan(spec, jobs))
        chosen = _spread(left, sample)
        used = Usage()
        if chosen:
            # The sample is asked now, at the normal price, even on a flow that batches.
            _, used = await self._send(dataclasses.replace(spec, batch=False), chosen)
        else:
            self.last_run = used
        return Estimate.scaled(used, rows=frame.height, calls=len(left), sampled=len(chosen))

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
        options = _Options(
            system_prompt,
            on_error,
            model,
            concurrency,
            max_retries,
            progress,
            web_search,
            web_fetch,
            examples,
        )
        score, _ = await self._score(df, prompt, expected, output_type, answer_column, options)
        return score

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
        web_search: bool | int = False,
        web_fetch: bool = False,
        answer_column: str = "answer",
        examples: Any = None,
    ) -> Comparison:
        """Score the same labelled rows on several models, to see which is good enough.

        Each model is scored as ``score`` would, one after another. The result prints as a
        table of matches and cost per model, and ``comparison.results`` holds each model's
        ``Score`` and ``Usage``. Every model is paid for. ``compare`` is the blocking form.
        """
        if not models:
            raise ValueError("models needs at least one model to compare")
        # Every model is resolved before any is paid for, so a typo in the list costs nothing.
        resolved = [resolve_model(model, self.api_keys) for model in models]
        results: list[ModelResult] = []
        for given, model in zip(models, resolved, strict=True):
            options = _Options(
                system_prompt,
                on_error,
                model,
                concurrency,
                max_retries,
                progress,
                web_search,
                web_fetch,
                examples,
            )
            score, usage = await self._score(
                df, prompt, expected, output_type, answer_column, options
            )
            name = given if isinstance(given, str) else model.model_id
            results.append(ModelResult(name, score, usage))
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

    @property
    def usage(self) -> Usage:
        return self._meter.total

    async def _score(
        self,
        df: Any,
        prompt: str,
        expected: str,
        output_type: Any,
        answer_column: str,
        options: "_Options",
    ) -> tuple[Score, Usage]:
        frame = adapt(df)
        if expected not in frame.columns:
            close = difflib.get_close_matches(expected, frame.columns, n=1)
            hint = f" Did you mean {close[0]!r}?" if close else ""
            raise ValueError(
                f"expected={expected!r} is not a column.{hint} Available: {frame.columns}."
            )
        if answer_column in frame.columns:
            raise ValueError(
                f"the model's answers would be written to {answer_column!r}, which is already a "
                "column. Pass answer_column= with another name."
            )
        if _is_model(output_type):
            raise TypeError(
                "score compares one answer with one expected value, so output_type cannot be a "
                "pydantic model. Score one field at a time with its own type."
            )
        scored = adapt(frame.keep([value is not None for value in frame.values(expected)]))
        results, usage = await self._ask(scored, prompt, output_type, expected, options)
        answers = column_cells(answer_column, results)
        matches = [
            same(want, got)
            for want, got in zip(scored.values(expected), answers[answer_column], strict=True)
        ]
        score = Score(
            rows=scored.height,
            matched=sum(matches),
            skipped=frame.height - scored.height,
            misses=adapt(scored.with_columns(answers)).keep([not match for match in matches]),
        )
        return score, usage

    async def _ask(
        self,
        frame: Frame,
        prompt: str,
        output_type: Any,
        answers: str | dict[str, str] | None,
        options: "_Options",
    ) -> tuple[list[RowResult], Usage]:
        """One call: every row of `frame` asked, with what that used.

        `answers` names where an example's right answer is found: a column, or a column per
        field. Every public method goes through here, so they all take the same options.
        """
        spec, jobs = self._prepare(frame, prompt, output_type, answers, options)
        return await self._send(spec, plan(spec, jobs))

    def _prepare(
        self,
        frame: Frame,
        prompt: str,
        output_type: Any,
        answers: str | dict[str, str] | None,
        options: "_Options",
    ) -> tuple[MapSpec, list[RowJob | Failed]]:
        """The checked settings of one call and its jobs, examples applied to both."""
        if options.examples is not None and answers is None:
            raise ValueError(
                "examples needs to know which column holds the right answer: pass output_column."
            )
        shown = Shown(options.examples, prompt, answers or "")
        spec = MapSpec(
            model=resolve_model(
                options.model if options.model is not None else self.model, self.api_keys
            ),
            system_prompt=shown.instructions(options.system_prompt),
            output_type=output_type,
            concurrency=self.concurrency if options.concurrency is None else options.concurrency,
            max_retries=self.max_retries if options.max_retries is None else options.max_retries,
            on_error=options.on_error,
            cache=self.cache,
            token_budget=self.token_budget,
            ask_repeats=self.ask_repeats,
            batch=self.batch,
            progress=self.progress if options.progress is None else options.progress,
            web_search=options.web_search,
            web_fetch=options.web_fetch,
        )
        return spec, shown.lead(build_jobs(frame, prompt))

    async def _send(
        self, spec: MapSpec, planned: Sequence[Planned | Failed]
    ) -> tuple[list[RowResult], Usage]:
        meter = self._meter.call()
        try:
            return await run(spec, planned, meter), meter.used
        finally:
            self.last_run = meter.used


@dataclass(frozen=True)
class _Options:
    """What every call accepts, in the order the public methods list it."""

    system_prompt: str | None
    on_error: ErrorPolicy
    model: Model | str | None
    concurrency: int | None
    max_retries: int | None
    progress: bool | None
    web_search: bool | int
    web_fetch: bool
    examples: Any


def _is_model(output_type: Any) -> bool:
    return isinstance(output_type, type) and issubclass(output_type, BaseModel)


def _field_columns(output_type: type[BaseModel], prefix: str) -> dict[str, str]:
    return {field: prefix + field for field in output_type.model_fields}


def _spread(jobs: list[T], count: int) -> list[T]:
    """Up to `count` jobs taken at even steps from first to last."""
    if len(jobs) <= count:
        return jobs
    if count == 1:
        return jobs[:1]
    step = (len(jobs) - 1) / (count - 1)
    return [jobs[round(position * step)] for position in range(count)]
