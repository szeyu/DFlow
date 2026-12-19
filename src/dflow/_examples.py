"""Worked examples: labelled rows shown to the model before it answers."""

import functools
import json
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from pydantic_ai import UserContent

from dflow._frames import adapt
from dflow._prompts import build_jobs
from dflow._rows import Failed, RowJob


class Shown:
    """The worked examples of one call, ready to be shown to the model.

    Text examples are written into the system prompt, so they are part of what an answer is
    cached under. An example that carries a file cannot be written there, so when any example
    has one, they all go in front of each row's own message, files included, and into its key.
    """

    def __init__(self, examples: Any, template: str, answers: str | dict[str, str]) -> None:
        self._pairs: list[tuple[RowJob, str]] = []
        if examples is None:
            return
        frame = adapt(examples)
        needed = [answers] if isinstance(answers, str) else list(answers.values())
        if missing := [column for column in needed if column not in frame.columns]:
            raise ValueError(
                f"examples needs the column {missing[0]!r} holding the right answer. "
                f"It has: {frame.columns}."
            )
        cells = {column: frame.values(column) for column in needed}
        for row, job in enumerate(build_jobs(frame, template)):
            if isinstance(job, Failed):
                raise ValueError(f"example row {row} cannot be used: {job.error}") from job.error
            self._pairs.append((job, _answer(row, answers, cells)))

    @property
    def _in_rows(self) -> bool:
        return any(not isinstance(job.prompt, str) for job, _ in self._pairs)

    def instructions(self, system_prompt: str | None) -> str | None:
        """The system prompt, with the examples added when they are all text."""
        if not self._pairs or self._in_rows:
            return system_prompt
        block = _HEADING + "\n\n".join(
            f"Input: {job.prompt}\nAnswer: {answer}" for job, answer in self._pairs
        )
        return f"{system_prompt}\n\n{block}" if system_prompt else block

    def lead(self, jobs: list[RowJob | Failed]) -> list[RowJob | Failed]:
        """The jobs, each led by the examples when the examples carry files."""
        if not self._in_rows:
            return jobs
        key = "examples\x00" + "\x00".join(f"{job.key}\x00{answer}" for job, answer in self._pairs)
        return [
            job
            if isinstance(job, Failed)
            else RowJob(job.index, functools.partial(self._led, job), f"{key}\x00\x00{job.key}")
            for job in jobs
        ]

    def _led(self, job: RowJob) -> list[UserContent]:
        content: list[UserContent] = [_HEADING]
        for example, answer in self._pairs:
            content += ["Input: ", *_parts(example), f"\nAnswer: {answer}\n\n"]
        content += ["Now answer this one.\n\n", *_parts(job)]
        return _merge_text(content)


_HEADING = "Examples of correct answers:\n\n"


def _parts(job: RowJob) -> Sequence[UserContent]:
    return [job.prompt] if isinstance(job.prompt, str) else job.prompt()


def _merge_text(content: list[UserContent]) -> list[UserContent]:
    merged: list[UserContent] = []
    for part in content:
        if isinstance(part, str) and merged and isinstance(merged[-1], str):
            merged[-1] += part
        else:
            merged.append(part)
    return merged


def _answer(row: int, answers: str | dict[str, str], cells: Mapping[str, Sequence[Any]]) -> str:
    if isinstance(answers, str):
        return _text(_present(cells[answers][row], row))
    return json.dumps(
        {field: _plain(_present(cells[column][row], row)) for field, column in answers.items()},
        default=str,
        ensure_ascii=False,
    )


def _present(value: Any, row: int) -> Any:
    if value is None:
        raise ValueError(f"example row {row} has no answer; every example needs one.")
    return value


def _plain(value: Any) -> Any:
    value = value.value if isinstance(value, Enum) else value
    return value.item() if hasattr(value, "item") else value


def _text(value: Any) -> str:
    value = _plain(value)
    return value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
