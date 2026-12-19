import asyncio
from dataclasses import dataclass
from typing import Any, Literal

from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelAuthenticationError, ModelNotFoundError, UserError
from pydantic_ai.models import Model

ErrorPolicy = Literal["raise", "null"]

# Errors that would fail every row the same way. They are raised whatever the error policy, so
# a wrong setup cannot turn into a column of empty cells. Quota and rate-limit errors are left
# out on purpose: they can start mid-run, and raising then would discard the rows already paid for.
SETUP_ERRORS = (UserError, ModelAuthenticationError, ModelNotFoundError, ImportError)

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
    on_error: ErrorPolicy


@dataclass(frozen=True)
class RowJob:
    index: int
    """Row position in the DataFrame, not its index label, so duplicate labels are safe."""
    prompt: str


@dataclass(frozen=True)
class Answered:
    index: int
    value: Any


@dataclass(frozen=True)
class Failed:
    index: int
    error: Exception


RowResult = Answered | Failed


async def run_jobs(spec: MapSpec, jobs: list[RowJob]) -> list[RowResult]:
    agent = Agent(spec.model, output_type=spec.output_type, instructions=spec.system_prompt)
    gate = asyncio.Semaphore(spec.concurrency)

    async def run_one(job: RowJob) -> RowResult:
        async with gate:
            try:
                run = await agent.run(job.prompt)
            except Exception as exc:
                if spec.on_error == "null" and not isinstance(exc, SETUP_ERRORS):
                    return Failed(job.index, exc)
                _annotate(exc, job)
                raise
        return Answered(job.index, run.output)

    first_error: Exception | None = None
    tasks: list[asyncio.Task[RowResult]] = []
    try:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run_one(job)) for job in jobs]
    except* Exception as failures:
        first_error = failures.exceptions[0]
    if first_error is not None:
        # TaskGroup cancels the remaining rows and wraps errors in a group; re-raise the
        # provider's own exception (outside the handler, keeping its cause) so callers can
        # catch it by its usual type.
        raise first_error
    return [task.result() for task in tasks]


def _annotate(exc: Exception, job: RowJob) -> None:
    exc.add_note(f"dflow: raised while processing row {job.index} (0-based position)")
    if _NO_QUESTION_MARKER in str(exc):
        exc.add_note(_NO_QUESTION_HINT)
