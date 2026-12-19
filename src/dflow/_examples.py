"""Worked examples: labelled rows shown to the model before it answers."""

import json
from collections.abc import Mapping, Sequence
from enum import Enum
from typing import Any

from dflow._frames import adapt
from dflow._prompts import build_jobs
from dflow._rows import RowJob


def with_examples(
    system_prompt: str | None, examples: Any, template: str, answers: str | dict[str, str]
) -> str | None:
    """The system prompt with each example row added as its filled prompt and right answer.

    `answers` names where an example's answer is: one column, or for typed columns a mapping
    from field name to column. The examples travel in the system prompt, so they are part of
    what an answer is cached under.
    """
    if examples is None:
        return system_prompt
    frame = adapt(examples)
    needed = [answers] if isinstance(answers, str) else list(answers.values())
    if missing := [column for column in needed if column not in frame.columns]:
        raise ValueError(
            f"examples needs the column {missing[0]!r} holding the right answer. "
            f"It has: {frame.columns}."
        )
    cells = {column: frame.values(column) for column in needed}
    shown: list[str] = []
    for row, job in enumerate(build_jobs(frame, template)):
        if not isinstance(job, RowJob) or not isinstance(job.prompt, str):
            raise ValueError(
                "examples= works with text prompts only: an example cannot carry an image or "
                f"a document, and example row {row} could not be written as text."
            )
        shown.append(f"Input: {job.prompt}\nAnswer: {_answer(row, answers, cells)}")
    if not shown:
        return system_prompt
    block = "Examples of correct answers:\n\n" + "\n\n".join(shown)
    return f"{system_prompt}\n\n{block}" if system_prompt else block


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
