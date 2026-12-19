from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def prompt_of(messages: list[ModelMessage]) -> str:
    return str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))


def recording_model(fail_on: str | None = None) -> tuple[FunctionModel, list[str]]:
    """Answers each prompt in upper case, recording it; raises for the prompt `fail_on`."""
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = prompt_of(messages)
        calls.append(prompt)
        if prompt == fail_on:
            raise RuntimeError(f"provider exploded on {prompt}")
        return ModelResponse(parts=[TextPart(prompt.upper())])

    return FunctionModel(respond, model_name="recording"), calls


DF = pd.DataFrame({"review": ["a", "b", "c"]})


def test_second_run_answers_from_the_cache_without_calling_the_model(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    first_model, first_calls = recording_model()
    second_model, second_calls = recording_model()

    first = DFlow(model=first_model, cache=cache).map_column(
        DF, prompt="{review}", output_column="x"
    )
    second = DFlow(model=second_model, cache=cache).map_column(
        DF, prompt="{review}", output_column="x"
    )

    assert sorted(first_calls) == ["a", "b", "c"]
    assert second_calls == []
    pd.testing.assert_frame_equal(first, second)


def test_an_interrupted_run_resumes_with_only_the_missing_rows(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    broken, _calls = recording_model(fail_on="c")
    fixed, fixed_calls = recording_model()

    with pytest.raises(RuntimeError, match="exploded on c"):
        DFlow(model=broken, cache=cache, concurrency=1).map_column(
            DF, prompt="{review}", output_column="x"
        )
    out = DFlow(model=fixed, cache=cache).map_column(DF, prompt="{review}", output_column="x")

    assert fixed_calls == ["c"]
    assert out["x"].tolist() == ["A", "B", "C"]


def test_failed_rows_are_not_cached(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    broken, _calls = recording_model(fail_on="b")
    fixed, fixed_calls = recording_model()

    with pytest.warns(RuntimeWarning):
        DFlow(model=broken, cache=cache).map_column(
            DF, prompt="{review}", output_column="x", on_error="null"
        )
    DFlow(model=fixed, cache=cache).map_column(DF, prompt="{review}", output_column="x")

    assert fixed_calls == ["b"]


@pytest.mark.parametrize(
    "change", [{"prompt": "Different: {review}"}, {"system_prompt": "Be brief."}]
)
def test_a_different_question_is_asked_again(tmp_path: Path, change: dict[str, str]) -> None:
    model, calls = recording_model()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    row = DF.head(1)

    flow.map_column(row, prompt="{review}", output_column="x")
    flow.map_column(row, **{"prompt": "{review}", "output_column": "x"} | change)  # type: ignore[arg-type]

    assert len(calls) == 2


def test_a_different_model_or_output_type_is_asked_again(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    model, _calls = recording_model()
    other = FunctionModel(lambda m, i: ModelResponse(parts=[TextPart("7")]), model_name="other")
    row = DF.head(1)

    DFlow(model=model, cache=cache).map_column(row, prompt="{review}", output_column="x")
    by_other = DFlow(model=other, cache=cache).map_column(row, prompt="{review}", output_column="x")

    assert by_other["x"].tolist() == ["7"]


class Facts(BaseModel):
    product: str
    tags: list[str]


def test_typed_answers_come_back_from_the_cache_as_the_same_values(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(prompt_of(messages))
        args = {"product": "lamp", "tags": ["bright", "sturdy"]}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    flow = DFlow(model=FunctionModel(respond, model_name="facts"), cache=cache)
    row = DF.head(1)

    first = flow.map_columns(row, prompt="{review}", output_type=Facts)
    second = flow.map_columns(row, prompt="{review}", output_type=Facts)

    assert len(calls) == 1
    assert second["tags"].tolist() == [["bright", "sturdy"]]
    pd.testing.assert_frame_equal(first, second)


def test_a_half_written_last_line_is_ignored(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    model, calls = recording_model()
    flow = DFlow(model=model, cache=cache)

    flow.map_column(DF, prompt="{review}", output_column="x")
    with cache.open("a") as file:
        file.write('{"key": "abc", "val')
    out = flow.map_column(DF, prompt="{review}", output_column="x")

    assert len(calls) == 3
    assert out["x"].tolist() == ["A", "B", "C"]


def test_no_cache_file_is_written_unless_asked(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    model, _calls = recording_model()

    DFlow(model=model).map_column(DF, prompt="{review}", output_column="x")

    assert list(tmp_path.iterdir()) == []


def test_a_stored_answer_that_no_longer_fits_the_type_is_asked_again(tmp_path: Path) -> None:
    cache = tmp_path / "answers.jsonl"
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(prompt_of(messages))
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, {"response": 7})])

    flow = DFlow(model=FunctionModel(respond, model_name="ints"), cache=cache)
    row = DF.head(1)
    flow.map_column(row, prompt="{review}", output_column="n", output_type=int)
    cache.write_text(cache.read_text().replace('"value": 7', '"value": "seven"'))

    out = flow.map_column(row, prompt="{review}", output_column="n", output_type=int)

    assert out["n"].tolist() == [7]
    assert len(calls) == 2
