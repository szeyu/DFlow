from typing import Literal

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow

pl = pytest.importorskip("polars")


def prompt_of(messages: list[ModelMessage]) -> str:
    return str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))


def shouting_model() -> tuple[FunctionModel, list[str]]:
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(prompt_of(messages))
        if "explode" in seen[-1]:
            raise RuntimeError("provider exploded")
        return ModelResponse(parts=[TextPart(seen[-1].upper())])

    return FunctionModel(respond), seen


def test_polars_in_polars_out_with_the_input_untouched() -> None:
    df = pl.DataFrame({"review": ["good", "bad"]})
    model, _seen = shouting_model()

    out = DFlow(model=model).map_column(df, prompt="{review}", output_column="shout")

    assert isinstance(out, pl.DataFrame)
    assert out.columns == ["review", "shout"]
    assert out["shout"].to_list() == ["GOOD", "BAD"]
    assert df.columns == ["review"]


def test_polars_nulls_render_as_empty_text() -> None:
    df = pl.DataFrame({"note": ["late", None], "price": [1.5, None]})
    model, seen = shouting_model()

    DFlow(model=model, concurrency=1).map_column(
        df, prompt="[{note}] [{price:.1f}]", output_column="x"
    )

    assert seen == ["[late] [1.5]", "[] []"]


def test_polars_failed_row_is_null() -> None:
    df = pl.DataFrame({"review": ["fine", "explode", "ok"]})
    model, _seen = shouting_model()

    with pytest.warns(RuntimeWarning, match="1 of 3 rows failed"):
        out = DFlow(model=model).map_column(
            df, prompt="{review}", output_column="x", on_error="null"
        )

    assert out["x"].to_list() == ["FINE", None, "OK"]


class Judged(BaseModel):
    sentiment: Literal["positive", "negative"]
    topics: list[str]


def test_polars_map_columns_adds_one_column_per_field() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        good = "good" in prompt_of(messages)
        args = {"sentiment": "positive" if good else "negative", "topics": ["food"] if good else []}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    df = pl.DataFrame({"review": ["good food", "bad"]})

    out = DFlow(model=FunctionModel(respond)).map_columns(
        df, prompt="{review}", output_type=Judged, prefix="j_"
    )

    assert out.columns == ["review", "j_sentiment", "j_topics"]
    assert out["j_sentiment"].to_list() == ["positive", "negative"]
    assert out["j_topics"].to_list() == [["food"], []]


def test_polars_steps_chain_with_pipe() -> None:
    df = pl.DataFrame({"review": ["good"]})
    model, _seen = shouting_model()
    flow = DFlow(model=model)

    out = df.pipe(flow.map_column, prompt="{review}", output_column="a").pipe(
        flow.map_column, prompt="{a}!", output_column="b"
    )

    assert out["b"].to_list() == ["GOOD!"]


def test_lazy_frame_is_rejected_with_a_hint() -> None:
    model, _seen = shouting_model()

    with pytest.raises(TypeError, match="collect"):
        DFlow(model=model).map_column(
            pl.LazyFrame({"review": ["a"]}), prompt="{review}", output_column="x"
        )
