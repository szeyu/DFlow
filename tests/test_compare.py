from decimal import Decimal
from typing import Any

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import Comparison, DFlow

LABELLED = pd.DataFrame({"review": ["a", "b", "c", "d"], "label": ["x", "x", "y", "y"]})


def fixed(answer: str, cost: str | None, name: str) -> FunctionModel:
    """Answers every row with `answer`, at `cost` dollars a call when given."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        price: dict[str, Any] = {} if cost is None else {"cost": Decimal(cost)}
        return ModelResponse(
            parts=[TextPart(answer)], usage=RequestUsage(input_tokens=10, output_tokens=2, **price)
        )

    return FunctionModel(respond, model_name=name)


def test_compare_scores_each_model_on_the_same_rows_with_its_cost() -> None:
    cheap, dear = fixed("x", "0.001", "cheap"), fixed("y", "0.01", "dear")

    comparison = DFlow(model=cheap).compare(
        LABELLED, prompt="{review}", expected="label", models=[cheap, dear]
    )

    assert isinstance(comparison, Comparison)
    assert [(r.model, r.score.matched, r.usage.cost) for r in comparison.results] == [
        ("function:cheap", 2, Decimal("0.004")),
        ("function:dear", 2, Decimal("0.04")),
    ]
    assert str(comparison) == (
        "model           match         cost\n"
        "function:cheap  2 of 4 (50%)  $0.004\n"
        "function:dear   2 of 4 (50%)  $0.04"
    )


def test_a_model_without_a_known_price_shows_its_tokens() -> None:
    free = fixed("x", None, "free")

    comparison = DFlow(model=free).compare(
        LABELLED, prompt="{review}", expected="label", models=[free]
    )

    assert str(comparison).endswith("function:free  2 of 4 (50%)  48 tokens")


def test_each_models_misses_are_kept_and_usage_adds_up() -> None:
    right, wrong = fixed("x", None, "right"), fixed("z", None, "wrong")
    flow = DFlow(model=right)

    comparison = flow.compare(
        LABELLED.head(2), prompt="{review}", expected="label", models=[right, wrong]
    )

    assert [len(r.score.misses) for r in comparison.results] == [0, 2]
    assert flow.usage.rows == 4


async def test_async_form_and_an_empty_list_of_models_is_refused() -> None:
    model = fixed("x", None, "one")
    flow = DFlow(model=model)

    comparison = await flow.acompare(LABELLED, prompt="{review}", expected="label", models=[model])
    assert len(comparison.results) == 1

    with pytest.raises(ValueError, match="models"):
        await flow.acompare(LABELLED, prompt="{review}", expected="label", models=[])
