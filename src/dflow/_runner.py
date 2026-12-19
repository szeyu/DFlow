import asyncio
import contextlib
import contextvars
import random
import sys
import warnings
from collections.abc import Coroutine, Generator, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from pydantic_ai import Agent, UserContent
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.capabilities import (
    AbstractCapability,
    BatchModelRequests,
    WebFetch,
    WebSearch,
)
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelServerError,
    ModelUnavailableError,
    UserError,
)

from dflow._cache import MISS, AnswerCache
from dflow._progress import open_progress
from dflow._rows import Answered, Failed, RowJob, RowResult
from dflow._spec import MapSpec
from dflow._usage import CallMeter

# Errors that would fail every row the same way. They are raised whatever the error policy, so
# a wrong setup cannot turn into a column of empty cells. Quota and rate-limit errors are left
# out on purpose: they can start mid-run, and raising then would discard the rows already paid for.
SETUP_ERRORS = (UserError, ModelAuthenticationError, ModelNotFoundError, ImportError)

# Errors a wait can fix. An exhausted quota is not one of them, so it is not retried.
RETRYABLE_ERRORS = (
    ModelRateLimitError,
    ModelUnavailableError,
    ModelServerError,
    ModelConnectionError,
)
_BACKOFF_CAP_SECONDS = 30.0

# With batch on: how long rows gather before the batch is submitted, and how long to wait
# before first asking the provider whether it is done (the wait then grows by half each time).
BATCH_GATHER_SECONDS = 5.0
BATCH_POLL_SECONDS = 30.0
_RETRY_AFTER_CAP_SECONDS = 60.0

# Pydantic AI's wording when a decision model (such as TypeSafe's Jev) is given a yes/no output
# with no question. Its advice not to use a `system_prompt` is about its own parameter of that
# name; dflow's `system_prompt` is sent as instructions, which is what the model needs.
_NO_QUESTION_MARKER = "asks the model nothing"
_NO_QUESTION_HINT = (
    "dflow: with a decision model, pass the question as system_prompt=... (dflow sends it as "
    "instructions), or use map_columns with a description on each field. Keep prompt= for the "
    "text being judged."
)


class TokenBudgetExceeded(RuntimeError):
    """A row was not sent because the flow had already used its token budget."""


class _NotSent:
    """Stands for a row that was held back because another row had already stopped the call."""


_NOT_SENT = _NotSent()


@dataclass(frozen=True, eq=False)
class Planned:
    """One row of a call's plan: its job, and how its answer will be come by."""

    job: RowJob
    cache_key: str
    """What the answer is stored under. With ask_repeats each repeat is its own question, so
    it has its own entry."""
    repeats: "Planned | None" = None
    """The earlier row that asks exactly the same thing and whose answer this row takes."""


def plan(spec: MapSpec, jobs: Sequence[RowJob | Failed]) -> list[Planned | Failed]:
    """Decide, row by row, what a call will do. A run executes the plan and an estimate samples
    from it, so the two cannot disagree about which rows are sent or what they are stored under.

    A job that arrives already failed (its cell could not be used) is kept in the plan, with
    two exceptions that raise here, before any model call is paid for: under "raise", and when
    no row at all could be built, which is a mistake in the setup whatever the policy.
    """
    unusable = [job for job in jobs if isinstance(job, Failed)]
    if unusable and (spec.limits.on_error == "raise" or len(unusable) == len(jobs)):
        _annotate(unusable[0].error, unusable[0].index)
        raise unusable[0].error
    planned: list[Planned | Failed] = []
    first_asking: dict[str, Planned] = {}
    times_asked: dict[str, int] = {}
    for job in jobs:
        if isinstance(job, Failed):
            planned.append(job)
            continue
        asked_before = times_asked.get(job.key, 0)
        times_asked[job.key] = asked_before + 1
        if asked_before and not spec.limits.ask_repeats:
            planned.append(Planned(job, job.key, repeats=first_asking[job.key]))
            continue
        key = f"{job.key}\x00repeat {asked_before}" if asked_before else job.key
        planned.append(Planned(job, key))
        first_asking.setdefault(job.key, planned[-1])  # type: ignore[arg-type]
    return planned


def to_send(spec: MapSpec, planned: Sequence[Planned | Failed]) -> list[Planned]:
    """The rows of a plan the model would be called for: not repeats of an earlier row, and not
    rows whose answer is already in the cache."""
    cache = open_cache(spec)
    return [
        row
        for row in planned
        if isinstance(row, Planned)
        and row.repeats is None
        and (cache is None or cache.lookup(row.cache_key) is MISS)
    ]


async def run(
    spec: MapSpec, planned: Sequence[Planned | Failed], meter: CallMeter
) -> list[RowResult]:
    """Answer every row of a plan, or apply the error policy to the ones that cannot be answered.

    Each row that finishes is added to `meter` as it finishes, so what was paid for is known
    even when the call ends by raising or by being interrupted.

    A row that arrives already failed follows the same policy as a failed model call.

    When a row raises, no further row is sent, but rows already with the model are left to
    finish: they are paid for, so their answers are counted and cached before the error is
    raised.
    """
    batching = _batching() if spec.limits.batch else None
    agent: Agent[None, Any] = Agent(
        spec.ask.model,
        output_type=spec.ask.output_type,
        instructions=spec.ask.system_prompt,
        capabilities=[*_web_capabilities(spec), *([batching] if batching else [])],
    )
    # A batch wants every row queued at once, so the cap on calls in flight does not apply,
    # and it resubmits failed requests itself, so dflow does not retry on top of that.
    gate = asyncio.Semaphore(max(len(planned), 1) if batching else spec.limits.concurrency)
    retries = 0 if batching else spec.limits.max_retries
    cache = open_cache(spec)
    progress = open_progress(len(planned), spec.limits.progress)
    stopped_by: Exception | None = None

    async def ask(job: RowJob, cache_key: str) -> RowResult | _NotSent:
        nonlocal stopped_by
        if cache is not None and (stored := cache.lookup(cache_key)) is not MISS:
            return Answered(job.index, stored, from_cache=True)
        async with gate:
            if stopped_by is not None:
                return _NOT_SENT
            try:
                if (
                    spec.limits.token_budget is not None
                    and meter.tokens_spent >= spec.limits.token_budget
                ):
                    raise TokenBudgetExceeded(
                        f"token budget of {spec.limits.token_budget:,} reached "
                        f"({meter.tokens_spent:,} used), so this row was not sent"
                    )
                prompt = job.prompt if isinstance(job.prompt, str) else job.prompt()
                run = await _answer(agent, prompt, retries)
            except Exception as exc:
                if spec.limits.on_error == "null" and not isinstance(exc, SETUP_ERRORS):
                    return Failed(job.index, exc)
                if stopped_by is None:
                    _annotate(exc, job.index)
                    stopped_by = exc
                return _NOT_SENT
        answered = Answered(
            job.index,
            run.output,
            run.usage.input_tokens,
            run.usage.output_tokens,
            cost=run.usage.cost,
        )
        if cache is not None:
            try:
                cache.store(cache_key, run.output)
            except OSError as exc:
                # The row is paid for, so it is still counted; the call stops like any other
                # error that would hit every row, such as a full disk.
                if stopped_by is None:
                    stopped_by = exc
        return answered

    async def repeat(
        job: RowJob, first: asyncio.Task[RowResult | _NotSent]
    ) -> RowResult | _NotSent:
        """The answer an earlier row got for the same question, as this row's result."""
        match await first:
            case Answered(value=value, from_cache=from_cache):
                return Answered(job.index, value, from_cache=from_cache, repeated=not from_cache)
            case Failed(error=error):
                return Failed(job.index, error)
            case not_sent:
                return not_sent

    async def finish(row: Coroutine[Any, Any, RowResult | _NotSent]) -> RowResult | _NotSent:
        result = await row
        if not isinstance(result, _NotSent):
            meter.add(result)
        progress.advance()
        return result

    async def passed_on(job: Failed) -> RowResult:
        return job

    if cache is not None and any(
        isinstance(row, Planned) and row.repeats is None and cache.lookup(row.cache_key) is MISS
        for row in planned
    ):
        cache.require_writable()
    tasks: list[asyncio.Task[RowResult | _NotSent]] = []
    asking: dict[int, asyncio.Task[RowResult | _NotSent]] = {}
    try:
        async with batching or contextlib.nullcontext(), asyncio.TaskGroup() as group:
            for row in planned:
                if isinstance(row, Failed):
                    tasks.append(group.create_task(finish(passed_on(row))))
                elif row.repeats is not None:
                    earlier = asking[id(row.repeats)]
                    tasks.append(group.create_task(finish(repeat(row.job, earlier))))
                else:
                    tasks.append(group.create_task(finish(ask(row.job, row.cache_key))))
                    asking[id(row)] = tasks[-1]
    finally:
        progress.close()
    if stopped_by is not None:
        raise stopped_by
    results = [result for task in tasks if not isinstance(result := task.result(), _NotSent)]
    _warn_failures(results)
    return results


def _batching() -> BatchModelRequests:
    return BatchModelRequests(
        max_wait=timedelta(seconds=BATCH_GATHER_SECONDS),
        poll_interval=timedelta(seconds=BATCH_POLL_SECONDS),
    )


def _web_capabilities(spec: MapSpec) -> list[AbstractCapability[Any]]:
    """The provider's own search and page-fetch tools. A model without them raises UserError."""
    capabilities: list[AbstractCapability[Any]] = []
    if spec.ask.web_search is True:
        capabilities.append(WebSearch())
    elif spec.ask.web_search:
        capabilities.append(WebSearch(max_uses=spec.ask.web_search))
    if spec.ask.web_fetch:
        capabilities.append(WebFetch())
    return capabilities


def open_cache(spec: MapSpec) -> AnswerCache | None:
    if spec.limits.cache is None:
        return None
    return AnswerCache(spec.limits.cache, spec.ask)


async def _answer(
    agent: Agent[None, Any], prompt: str | Sequence[UserContent], max_retries: int
) -> AgentRunResult[Any]:
    """One row's finished run, waiting and trying again while the provider is rate-limited or down.

    The caller holds its concurrency slot while this waits, so a rate-limited run slows down
    instead of sending the next row straight into the same limit.
    """
    attempt = 0
    while True:
        try:
            return await agent.run(prompt)
        except RETRYABLE_ERRORS as exc:
            if attempt >= max_retries:
                if max_retries:
                    exc.add_note(f"dflow: gave up after {max_retries} retries")
                raise
            await asyncio.sleep(_retry_delay(exc, attempt))
            attempt += 1


def _retry_delay(exc: ModelAPIError, attempt: int) -> float:
    """The provider's own retry-after if it gave one, otherwise exponential backoff with jitter."""
    if exc.retry_after is not None:
        return min(max(exc.retry_after, 0.0), _RETRY_AFTER_CAP_SECONDS)
    return min(2.0**attempt, _BACKOFF_CAP_SECONDS) * random.uniform(0.5, 1.0)


def _annotate(exc: Exception, row: int) -> None:
    exc.add_note(f"dflow: raised while processing row {row} (0-based position)")
    if _NO_QUESTION_MARKER in str(exc):
        exc.add_note(_NO_QUESTION_HINT)


def _warn_failures(results: list[RowResult]) -> None:
    failed = [r for r in results if isinstance(r, Failed)]
    if not failed:
        return
    first = failed[0]
    filename, lineno = _caller()
    warnings.warn_explicit(
        f"{len(failed)} of {len(results)} rows failed and were left empty; "
        f"first failure at row {first.index}: {first.error!r}",
        RuntimeWarning,
        filename,
        lineno,
    )


_INTERNAL = (str(Path(__file__).parent), str(Path(asyncio.__file__).parent))


_CALLED_FROM: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar(
    "dflow_called_from", default=None
)


@contextlib.contextmanager
def called_from(filename: str, line: int) -> Generator[None, None, None]:
    """Name the caller's line for a call that runs on another thread, where the stack no longer
    leads back to it."""
    token = _CALLED_FROM.set((filename, line))
    try:
        yield
    finally:
        _CALLED_FROM.reset(token)


def _caller() -> tuple[str, int]:
    """The file and line of the code that called DFlow, past DFlow's and asyncio's own frames.

    A fixed stack depth cannot find it: the sync methods run through asyncio and the async
    ones do not.
    """
    if (known := _CALLED_FROM.get()) is not None:
        return known
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_INTERNAL):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno
