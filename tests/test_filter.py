import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def judge(fail_on: str | None = None) -> tuple[FunctionModel, list[str]]:
    """Says yes when the text contains 'bad'; records each prompt and the instructions."""
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        seen.append(f"{info.instructions or ''}|{prompt}")
        if fail_on is not None and fail_on in prompt:
            raise RuntimeError("provider exploded")
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, {"response": "bad" in prompt})]
        )

    return FunctionModel(respond, model_name="judge"), seen


DF = pd.DataFrame({"review": ["bad soup", "great", "bad chair", "fine"]}, index=[10, 11, 12, 13])


def test_keeps_the_rows_the_model_says_yes_to() -> None:
    model, _seen = judge()

    out = DFlow(model=model).filter(DF, prompt="Is this a complaint? {review}")

    assert out["review"].tolist() == ["bad soup", "bad chair"]
    assert list(out.columns) == ["review"]
    assert out.index.tolist() == [10, 12]
    assert len(DF) == 4


def test_the_question_can_go_in_the_system_prompt() -> None:
    model, seen = judge()

    DFlow(model=model).filter(
        DF.head(1), prompt="{review}", system_prompt="Is the customer complaining?"
    )

    assert seen == ["Is the customer complaining?|bad soup"]


def test_rows_that_fail_are_dropped_with_a_warning_when_errors_are_nulled() -> None:
    model, _seen = judge(fail_on="chair")

    with pytest.warns(RuntimeWarning, match="1 of 4 rows failed"):
        out = DFlow(model=model).filter(DF, prompt="{review}", on_error="null")

    assert out["review"].tolist() == ["bad soup"]


async def test_async_form() -> None:
    model, _seen = judge()

    out = await DFlow(model=model).afilter(DF, prompt="{review}")

    assert len(out) == 2


def test_filter_chains_with_pipe_and_counts_usage() -> None:
    model, _seen = judge()
    flow = DFlow(model=model)

    out = DF.pipe(flow.filter, prompt="{review}").pipe(
        flow.map_column, prompt="{review}", output_column="again", output_type=bool
    )

    assert out["again"].tolist() == [True, True]
    assert flow.usage.rows == 6


def test_filter_works_on_polars() -> None:
    pl = pytest.importorskip("polars")
    model, _seen = judge()

    out = DFlow(model=model).filter(pl.DataFrame({"review": ["bad", "good"]}), prompt="{review}")

    assert isinstance(out, pl.DataFrame)
    assert out["review"].to_list() == ["bad"]
