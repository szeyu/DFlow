import asyncio
from dataclasses import dataclass
from typing import Any, Literal

from pydantic_ai import Agent
from pydantic_ai.models import Model

ErrorPolicy = Literal["raise", "null"]


@dataclass(frozen=True)
class MapSpec:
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
class RowResult:
    index: int
    value: Any
    error: Exception | None = None


async def run_jobs(spec: MapSpec, jobs: list[RowJob]) -> list[RowResult]:
    agent = Agent(spec.model, output_type=spec.output_type, instructions=spec.system_prompt)
    gate = asyncio.Semaphore(spec.concurrency)

    async def run_one(job: RowJob) -> RowResult:
        async with gate:
            try:
                run = await agent.run(job.prompt)
            except Exception as exc:
                if spec.on_error == "null":
                    return RowResult(job.index, None, exc)
                exc.add_note(f"dflow: raised while processing row {job.index} (0-based position)")
                raise
        return RowResult(job.index, run.output)

    first_error: Exception | None = None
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
