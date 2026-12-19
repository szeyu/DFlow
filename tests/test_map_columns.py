import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


class Extract(BaseModel):
    product: str
    stars: int


def extracting_model() -> FunctionModel:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
        product, stars = str(prompt).removeprefix("Extract: ").split(",")
        args = {"product": product, "stars": int(stars)}
        return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])

    return FunctionModel(respond)


def test_one_column_per_field() -> None:
    df = pd.DataFrame({"review": ["lamp,4", "desk,2"]}, index=[10, 20])

    out = DFlow(model=extracting_model()).map_columns(
        df, prompt="Extract: {review}", output_type=Extract
    )

    assert list(out.columns) == ["review", "product", "stars"]
    assert out.index.tolist() == [10, 20]
    assert out["product"].tolist() == ["lamp", "desk"]
    assert out["stars"].tolist() == [4, 2]
    assert list(df.columns) == ["review"]


def test_prefix_names_the_new_columns() -> None:
    df = pd.DataFrame({"review": ["lamp,4"]})

    out = DFlow(model=extracting_model()).map_columns(
        df, prompt="Extract: {review}", output_type=Extract, prefix="x_"
    )

    assert list(out.columns) == ["review", "x_product", "x_stars"]


def test_output_type_must_be_a_pydantic_model() -> None:
    df = pd.DataFrame({"review": ["lamp,4"]})

    with pytest.raises(TypeError, match="BaseModel"):
        DFlow(model=extracting_model()).map_columns(
            df,
            prompt="{review}",
            output_type=str,  # type: ignore[arg-type]
        )
