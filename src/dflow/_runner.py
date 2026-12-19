import asyncio
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic_ai import Agent, UserContent
from pydantic_ai.agent import AgentRunResult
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
    """Everything one map call needs besides the DataFrame."""

    prompt: str
    model: Model
    system_prompt: str | None
    output_type: Any
    concurrency: int
    max_retries: int
    on_error: ErrorPolicy
    cache: Path | None
    progress: bool


@dataclass(frozen=True)
class RowJob:
    index: int
    """Row position in the DataFrame, not its index label, so duplicate labels are safe."""
    prompt: str | Callable[[], Sequence[UserContent]]
    """The text to send, or a function that builds text and images when the row is sent."""
    key: str
    """Text that identifies this prompt, images included; what an answer is cached under."""


@dataclass(frozen=True)
class Answered:
    index: int
    value: Any
    input_tokens: int = 0
    output_tokens: int = 0
    from_cache: bool = False


@dataclass(frozen=True)
class Failed:
    index: int
    error: Exception


RowResult = Answered | Failed


async def run_jobs(spec: MapSpec, jobs: list[RowJob]) -> list[RowResult]:
    agent = Agent(spec.model, output_type=spec.output_type, instructions=spec.system_prompt)
    gate = asyncio.Semaphore(spec.concurrency)
    cache = _open_cache(spec)
    progress = open_progress(len(jobs), spec.progress)

    async def run_one(job: RowJob) -> RowResult:
        if cache is not None and (stored := cache.lookup(job.key)) is not MISS:
            return Answered(job.index, stored, from_cache=True)
        async with gate:
            try:
                prompt = job.prompt if isinstance(job.prompt, str) else job.prompt()
                run = await _answer(agent, prompt, spec.max_retries)
            except Exception as exc:
                if spec.on_error == "null" and not isinstance(exc, SETUP_ERRORS):
                    return Failed(job.index, exc)
                _annotate(exc, job)
                raise
        if cache is not None:
            cache.store(job.key, run.output)
        return Answered(job.index, run.output, run.usage.input_tokens, run.usage.output_tokens)

    async def run_and_count(job: RowJob) -> RowResult:
        result = await run_one(job)
        progress.advance()
        return result

    first_error: Exception | None = None
    tasks: list[asyncio.Task[RowResult]] = []
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run_and_count(job)) for job in jobs]
    except* Exception as failures:
        first_error = failures.exceptions[0]
    finally:
        progress.close()
    if first_error is not None:
        # TaskGroup cancels the remaining rows and wraps errors in a group; re-raise the
        # provider's own exception (outside the handler, keeping its cause) so callers can
        # catch it by its usual type.
        raise first_error
    return [task.result() for task in tasks]


def _open_cache(spec: MapSpec) -> AnswerCache | None:
    if spec.cache is None:
        return None
    return AnswerCache(
        spec.cache,
        model_id=spec.model.model_id,
        system_prompt=spec.system_prompt,
        output_type=spec.output_type,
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


def _annotate(exc: Exception, job: RowJob) -> None:
    exc.add_note(f"dflow: raised while processing row {job.index} (0-based position)")
    if _NO_QUESTION_MARKER in str(exc):
        exc.add_note(_NO_QUESTION_HINT)
