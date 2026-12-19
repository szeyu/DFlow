from typing import Any

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def model(fail_on: str | None = None) -> tuple[FunctionModel, list[str]]:
    calls: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        calls.append(prompt)
        if prompt == fail_on:
            raise RuntimeError("provider exploded")
        return ModelResponse(parts=[TextPart(prompt.upper())])

    return FunctionModel(respond, model_name="batchable"), calls


DF = pd.DataFrame({"review": ["a", "b", "c", "d", "e"]})


@pytest.fixture(autouse=True)
def quick_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    """Submit and check batches at once, where a real run waits seconds between steps."""
    monkeypatch.setattr("dflow._runner.BATCH_GATHER_SECONDS", 0.01)
    monkeypatch.setattr("dflow._runner.BATCH_POLL_SECONDS", 0.01)


def test_batch_answers_every_row_in_order() -> None:
    fake, calls = model()

    out = DFlow(model=fake, batch=True).map_column(DF, prompt="{review}", output_column="x")

    assert out["x"].tolist() == ["A", "B", "C", "D", "E"]
    assert sorted(calls) == ["a", "b", "c", "d", "e"]


def test_batch_sends_all_rows_together_whatever_the_concurrency() -> None:
    from pydantic_ai.models._batch_model import BatchPool

    batches: list[object] = []
    real_submit = BatchPool._submit  # type: ignore[attr-defined]

    async def counting_submit(self: BatchPool, queue: Any) -> None:
        batches.append(queue)
        await real_submit(self, queue)

    fake, calls = model()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(BatchPool, "_submit", counting_submit)
        DFlow(model=fake, batch=True, concurrency=1).map_column(
            DF, prompt="{review}", output_column="x"
        )

    assert len(batches) == 1
    assert len(calls) == 5


def test_batch_rows_that_fail_follow_the_error_policy() -> None:
    fake, _calls = model(fail_on="c")

    with pytest.warns(RuntimeWarning, match="1 of 5 rows failed"):
        out = DFlow(model=fake, batch=True, max_retries=0).map_column(
            DF, prompt="{review}", output_column="x", on_error="null"
        )

    assert out["x"].isna().tolist() == [False, False, True, False, False]


def test_batch_is_off_by_default() -> None:
    assert DFlow(model="test").batch is False
