import pandas as pd
import pytest
from pydantic_ai.exceptions import ModelQuotaExceededError, ModelRateLimitError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def flaky_model(failures: int, error: Exception) -> tuple[FunctionModel, list[int]]:
    """A model that raises `error` for the first `failures` calls, then answers 'ok'."""
    calls: list[int] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls.append(len(calls) + 1)
        if len(calls) <= failures:
            raise error
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond), calls


def rate_limited() -> ModelRateLimitError:
    # retry_after=0 is the provider saying "retry now", so the tests do not wait.
    return ModelRateLimitError("fake-model", "slow down", retry_after=0)


ROW = pd.DataFrame({"review": ["a"]})


def test_rate_limited_call_is_retried_until_it_succeeds() -> None:
    model, calls = flaky_model(failures=2, error=rate_limited())

    out = DFlow(model=model).map_column(ROW, prompt="{review}", output_column="x")

    assert out["x"].tolist() == ["ok"]
    assert len(calls) == 3


def test_gives_up_after_max_retries_and_raises_the_provider_error() -> None:
    model, calls = flaky_model(failures=99, error=rate_limited())

    with pytest.raises(ModelRateLimitError) as caught:
        DFlow(model=model, max_retries=2).map_column(ROW, prompt="{review}", output_column="x")

    assert len(calls) == 3
    assert any("2 retries" in note for note in caught.value.__notes__)


def test_exhausted_retries_follow_the_error_policy() -> None:
    model, _calls = flaky_model(failures=99, error=rate_limited())

    with pytest.warns(RuntimeWarning, match="1 of 1 rows failed"):
        out = DFlow(model=model, max_retries=1).map_column(
            ROW, prompt="{review}", output_column="x", on_error="null"
        )

    assert out["x"].isna().tolist() == [True]


def test_max_retries_zero_turns_retrying_off() -> None:
    model, calls = flaky_model(failures=99, error=rate_limited())

    with pytest.raises(ModelRateLimitError):
        DFlow(model=model, max_retries=0).map_column(ROW, prompt="{review}", output_column="x")

    assert len(calls) == 1


def test_per_call_max_retries_overrides_the_default() -> None:
    model, calls = flaky_model(failures=99, error=rate_limited())

    with pytest.raises(ModelRateLimitError):
        DFlow(model=model, max_retries=5).map_column(
            ROW, prompt="{review}", output_column="x", max_retries=1
        )

    assert len(calls) == 2


@pytest.mark.parametrize(
    "error",
    [
        ModelQuotaExceededError("fake-model", "out of credit"),
        RuntimeError("not a provider error"),
    ],
)
def test_errors_that_waiting_cannot_fix_are_not_retried(error: Exception) -> None:
    model, calls = flaky_model(failures=99, error=error)

    with pytest.raises(type(error)):
        DFlow(model=model).map_column(ROW, prompt="{review}", output_column="x")

    assert len(calls) == 1


def test_negative_max_retries_is_rejected() -> None:
    with pytest.raises(ValueError, match="max_retries"):
        DFlow(model="test", max_retries=-1)


def test_backs_off_when_the_provider_gives_no_retry_after() -> None:
    error = ModelRateLimitError("fake-model", "slow down")
    model, calls = flaky_model(failures=1, error=error)

    out = DFlow(model=model).map_column(ROW, prompt="{review}", output_column="x")

    assert out["x"].tolist() == ["ok"]
    assert len(calls) == 2


@pytest.fixture
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record every wait of a second or more instead of sleeping through it."""
    import asyncio

    recorded: list[float] = []
    real_sleep = asyncio.sleep

    async def fake_sleep(delay: float, *args: object) -> None:
        if delay > 0:
            recorded.append(delay)
        await real_sleep(0)

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)
    return recorded


def test_waits_as_long_as_the_provider_asks(waits: list[float]) -> None:
    error = ModelRateLimitError("fake-model", "slow down", retry_after=7)
    model, _calls = flaky_model(failures=2, error=error)

    DFlow(model=model).map_column(ROW, prompt="{review}", output_column="x")

    assert waits == [7, 7]


def test_a_very_long_retry_after_is_capped_at_a_minute(waits: list[float]) -> None:
    error = ModelRateLimitError("fake-model", "slow down", retry_after=3600)
    model, _calls = flaky_model(failures=1, error=error)

    DFlow(model=model).map_column(ROW, prompt="{review}", output_column="x")

    assert waits == [60]


def test_backoff_doubles_and_stops_growing_at_thirty_seconds(waits: list[float]) -> None:
    error = ModelRateLimitError("fake-model", "slow down")
    model, _calls = flaky_model(failures=7, error=error)

    DFlow(model=model, max_retries=7).map_column(ROW, prompt="{review}", output_column="x")

    ceilings = [1, 2, 4, 8, 16, 30, 30]
    assert len(waits) == 7
    assert all(top / 2 <= wait <= top for wait, top in zip(waits, ceilings, strict=True))
