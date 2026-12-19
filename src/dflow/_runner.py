import asyncio
import random
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic_ai import Agent, UserContent
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.capabilities import AbstractCapability, WebFetch, WebSearch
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
from pydantic_ai.models import Model

from dflow._cache import MISS, AnswerCache
from dflow._progress import open_progress
from dflow._rows import Answered, Failed, RowJob, RowResult

ErrorPolicy = Literal["raise", "null"]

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


@dataclass(frozen=True)
class MapSpec:
    """How one map call is run: the model, what to ask of it, and the limits it runs under."""

    model: Model
    system_prompt: str | None
    output_type: Any
    concurrency: int
    max_retries: int
    on_error: ErrorPolicy
    cache: Path | None
    progress: bool
    token_budget: int | None = None
    web_searches: int = 0
    """How many web searches one row may make; 0 turns searching off."""
    web_fetch: bool = False
    ask_repeats: bool = False
    """Send every row, even when an earlier row in the call asks exactly the same thing."""
    tokens_spent: int = 0
    """Tokens the flow had used before this call; they count against the budget."""

    def __post_init__(self) -> None:
        if self.on_error not in get_args(ErrorPolicy):
            raise ValueError(f"on_error must be 'raise' or 'null', got {self.on_error!r}")
        check_concurrency(self.concurrency)
        check_max_retries(self.max_retries)
        check_token_budget(self.token_budget)
        if self.web_searches < 0:
            raise ValueError("web_search must be True, False or a number of searches from 0 up")


def check_concurrency(concurrency: int) -> None:
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")


def check_max_retries(max_retries: int) -> None:
    if max_retries < 0:
        raise ValueError("max_retries must be 0 or more")


def check_token_budget(token_budget: int | None) -> None:
    if token_budget is not None and token_budget < 1:
        raise ValueError("token_budget must be at least 1, or None for no limit")


class TokenBudgetExceeded(RuntimeError):
    """A row was not sent because the flow had already used its token budget."""


async def run_jobs(
    spec: MapSpec,
    jobs: Sequence[RowJob | Failed],
    record: Callable[[list[RowResult]], None],
) -> list[RowResult]:
    """Answer every job, or apply the error policy to the ones that cannot be answered.

    `record` is called once with the rows that finished, also when the call ends by raising
    or by being interrupted, so what was paid for is known either way.

    A job that arrives already failed (its cell could not be used) follows the same policy as
    a failed model call, with two differences: under "raise" it is raised before any model call
    is paid for, and if no row at all could be built that is a mistake in the setup, so it is
    raised whatever the policy.
    """
    unusable = [job for job in jobs if isinstance(job, Failed)]
    if unusable and (spec.on_error == "raise" or len(unusable) == len(jobs)):
        _annotate(unusable[0].error, unusable[0].index)
        raise unusable[0].error
    agent: Agent[None, Any] = Agent(
        spec.model,
        output_type=spec.output_type,
        instructions=spec.system_prompt,
        capabilities=_web_capabilities(spec),
    )
    gate = asyncio.Semaphore(spec.concurrency)
    cache = _open_cache(spec)
    progress = open_progress(len(jobs), spec.progress)
    spent = spec.tokens_spent

    async def run_one(job: RowJob | Failed) -> RowResult:
        nonlocal spent
        if isinstance(job, Failed):
            return job
        if cache is not None and (stored := cache.lookup(job.key)) is not MISS:
            return Answered(job.index, stored, from_cache=True)
        async with gate:
            try:
                if spec.token_budget is not None and spent >= spec.token_budget:
                    raise TokenBudgetExceeded(
                        f"token budget of {spec.token_budget:,} reached ({spent:,} used), so "
                        f"this row was not sent"
                    )
                prompt = job.prompt if isinstance(job.prompt, str) else job.prompt()
                run = await _answer(agent, prompt, spec.max_retries)
            except Exception as exc:
                if spec.on_error == "null" and not isinstance(exc, SETUP_ERRORS):
                    return Failed(job.index, exc)
                _annotate(exc, job.index)
                raise
        spent += run.usage.input_tokens + run.usage.output_tokens
        if cache is not None:
            cache.store(job.key, run.output)
        return Answered(
            job.index,
            run.output,
            run.usage.input_tokens,
            run.usage.output_tokens,
            cost=run.usage.cost,
        )

    async def run_and_count(job: RowJob | Failed) -> RowResult:
        result = await run_one(job)
        progress.advance()
        return result

    async def repeat(job: RowJob, first: asyncio.Task[RowResult]) -> RowResult:
        """The answer an earlier row got for the same question, as this row's result."""
        match await first:
            case Answered(value=value, from_cache=from_cache):
                result: RowResult = Answered(
                    job.index, value, from_cache=from_cache, repeated=not from_cache
                )
            case Failed(error=error):
                result = Failed(job.index, error)
        progress.advance()
        return result

    first_error: Exception | None = None
    tasks: list[asyncio.Task[RowResult]] = []
    first_asking: dict[str, asyncio.Task[RowResult]] = {}
    try:
        async with asyncio.TaskGroup() as group:
            for job in jobs:
                first = None if isinstance(job, Failed) else first_asking.get(job.key)
                if isinstance(job, RowJob) and first is not None and not spec.ask_repeats:
                    tasks.append(group.create_task(repeat(job, first)))
                    continue
                tasks.append(group.create_task(run_and_count(job)))
                if isinstance(job, RowJob):
                    first_asking.setdefault(job.key, tasks[-1])
    except* Exception as failures:
        first_error = failures.exceptions[0]
    finally:
        progress.close()
        record([task.result() for task in tasks if _finished(task)])
    if first_error is not None:
        # TaskGroup cancels the remaining rows and wraps errors in a group; re-raise the
        # provider's own exception (outside the handler, keeping its cause) so callers can
        # catch it by its usual type.
        raise first_error
    results = [task.result() for task in tasks]
    _warn_failures(results)
    return results


def _web_capabilities(spec: MapSpec) -> list[AbstractCapability[Any]]:
    """The provider's own search and page-fetch tools. A model without them raises UserError."""
    capabilities: list[AbstractCapability[Any]] = []
    if spec.web_searches:
        capabilities.append(WebSearch(max_uses=spec.web_searches))
    if spec.web_fetch:
        capabilities.append(WebFetch())
    return capabilities


def _finished(task: asyncio.Task[RowResult]) -> bool:
    return task.done() and not task.cancelled() and task.exception() is None


def _open_cache(spec: MapSpec) -> AnswerCache | None:
    if spec.cache is None:
        return None
    return AnswerCache(
        spec.cache,
        model_id=spec.model.model_id,
        system_prompt=spec.system_prompt,
        output_type=spec.output_type,
        web=(spec.web_searches, spec.web_fetch),
    )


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


def _caller() -> tuple[str, int]:
    """The file and line of the code that called DFlow, past DFlow's and asyncio's own frames.

    A fixed stack depth cannot find it: the sync methods run through asyncio and the async
    ones do not.
    """
    frame = sys._getframe(1)
    while frame.f_back is not None and frame.f_code.co_filename.startswith(_INTERNAL):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno
