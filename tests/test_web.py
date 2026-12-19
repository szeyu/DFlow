from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai import WebFetchTool, WebSearchTool
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def web_model() -> tuple[FunctionModel, list[list[object]]]:
    """Records the provider-side tools each call was allowed to use."""
    offered: list[list[object]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        offered.append(list(info.model_request_parameters.native_tools))
        if info.output_tools:
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {"site": "example.com"})]
            )
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond, model_name="web"), offered


DF = pd.DataFrame({"company": ["Acme"]})


def test_no_web_tools_unless_asked() -> None:
    model, offered = web_model()

    DFlow(model=model).map_column(DF, prompt="{company}", output_column="x")

    assert offered == [[]]


def test_web_search_sets_no_limit_so_it_works_on_every_provider() -> None:
    model, offered = web_model()

    DFlow(model=model).map_column(DF, prompt="{company}", output_column="x", web_search=True)

    (tool,) = offered[0]
    assert isinstance(tool, WebSearchTool)
    assert tool.max_uses is None


def test_web_search_takes_the_number_of_searches_a_row_may_make() -> None:
    model, offered = web_model()

    DFlow(model=model).map_column(DF, prompt="{company}", output_column="x", web_search=5)

    assert offered[0][0].max_uses == 5  # type: ignore[attr-defined]


def test_web_fetch_lets_each_row_open_pages() -> None:
    model, offered = web_model()

    DFlow(model=model).map_column(DF, prompt="{company}", output_column="x", web_fetch=True)

    assert [type(tool) for tool in offered[0]] == [WebFetchTool]


class Site(BaseModel):
    site: str


def test_map_columns_can_search_and_fetch_together() -> None:
    model, offered = web_model()

    out = DFlow(model=model).map_columns(
        DF, prompt="{company}", output_type=Site, web_search=True, web_fetch=True
    )

    assert {type(tool) for tool in offered[0]} == {WebSearchTool, WebFetchTool}
    assert out["site"].tolist() == ["example.com"]


def test_an_answer_found_without_the_web_is_not_reused_for_a_web_call(tmp_path: Path) -> None:
    model, offered = web_model()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")

    flow.map_column(DF, prompt="{company}", output_column="x")
    flow.map_column(DF, prompt="{company}", output_column="x", web_search=True)
    flow.map_column(DF, prompt="{company}", output_column="x", web_search=True)

    assert len(offered) == 2


def test_a_model_that_cannot_search_is_a_setup_mistake() -> None:
    with pytest.raises(UserError, match="built-in tools"):
        DFlow(model="test").map_column(
            DF, prompt="{company}", output_column="x", web_search=True, on_error="null"
        )


def test_a_negative_number_of_searches_is_rejected() -> None:
    model, _offered = web_model()

    with pytest.raises(ValueError, match="web_search"):
        DFlow(model=model).map_column(DF, prompt="{company}", output_column="x", web_search=-1)
