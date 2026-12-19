import asyncio
import re
import sys
from collections.abc import Callable
from typing import Any, Literal

import pandas as pd
import pytest
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def user_prompt(messages: list[ModelMessage]) -> str:
    """The user prompt of the first request, which is the rendered row template."""
    for part in messages[0].parts:
        if isinstance(part, UserPromptPart):
            return str(part.content)
    raise AssertionError("no user prompt sent")


def text_model(answer: Callable[[str], str]) -> FunctionModel:
    """A model that answers each prompt in plain text with `answer(prompt)`."""

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(parts=[TextPart(answer(user_prompt(messages)))])

    return FunctionModel(respond)


def test_fills_new_column_with_answer_per_row() -> None:
    df = pd.DataFrame({"review": ["good", "bad"]})
    flow = DFlow(model=text_model(lambda prompt: prompt.upper()))

    out = flow.map_column(df, prompt="{review}", output_column="shout")

    assert out["shout"].tolist() == ["GOOD", "BAD"]


def test_input_untouched_and_index_and_order_preserved() -> None:
    df = pd.DataFrame({"review": ["a", "b", "c"]}, index=["x", "x", "y"])
    before = df.copy()
    flow = DFlow(model=text_model(lambda prompt: prompt + "!"))

    out = flow.map_column(df, prompt="{review}", output_column="loud")

    pd.testing.assert_frame_equal(df, before)
    assert out.index.tolist() == ["x", "x", "y"]
    assert out["loud"].tolist() == ["a!", "b!", "c!"]
    assert out["review"].tolist() == ["a", "b", "c"]


def test_prompt_sent_contains_that_rows_values() -> None:
    seen: list[str] = []

    def answer(prompt: str) -> str:
        seen.append(prompt)
        return "ok"

    df = pd.DataFrame({"name": ["Ann", "Bob"], "city": ["Oslo", "Rome"]})
    DFlow(model=text_model(answer)).map_column(
        df, prompt="{name} lives in {city}.", output_column="x"
    )

    assert sorted(seen) == ["Ann lives in Oslo.", "Bob lives in Rome."]


def counting_model() -> tuple[FunctionModel, list[str]]:
    calls: list[str] = []

    def answer(prompt: str) -> str:
        calls.append(prompt)
        return "ok"

    return text_model(answer), calls


@pytest.mark.parametrize(
    "template", ["{revew}", "{ review }", "{review} {0}", "{review.upper}", "{revew:.2f}"]
)
def test_bad_placeholder_raises_before_any_model_call(template: str) -> None:
    model, calls = counting_model()
    df = pd.DataFrame({"review": ["a", "b"]})

    with pytest.raises(ValueError, match="placeholder"):
        DFlow(model=model).map_column(df, prompt=template, output_column="x")

    assert calls == []


def test_doubled_braces_stay_literal() -> None:
    model, calls = counting_model()
    df = pd.DataFrame({"review": ["a"]})

    DFlow(model=model).map_column(df, prompt='{{"text": "{review}"}}', output_column="x")

    assert calls == ['{"text": "a"}']


def test_system_prompt_reaches_the_model() -> None:
    seen: list[str | None] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.instructions)
        return ModelResponse(parts=[TextPart("ok")])

    df = pd.DataFrame({"review": ["a"]})
    DFlow(model=FunctionModel(respond)).map_column(
        df, prompt="{review}", output_column="x", system_prompt="Answer in French."
    )

    assert seen == ["Answer in French."]


def test_literal_output_type_yields_only_allowed_values() -> None:
    attempts: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        # First attempt for each row is off-list; Pydantic AI should reject it and retry.
        first_try = len(messages) == 1
        label = "great" if first_try else "positive"
        attempts.append(label)
        tool = info.output_tools[0]
        return ModelResponse(parts=[ToolCallPart(tool.name, {"response": label})])

    df = pd.DataFrame({"review": ["a", "b"]})
    out = DFlow(model=FunctionModel(respond)).map_column(
        df,
        prompt="{review}",
        output_column="sentiment",
        output_type=Literal["positive", "negative", "neutral"],
    )

    assert "great" in attempts
    assert out["sentiment"].tolist() == ["positive", "positive"]


def test_concurrency_is_bounded_and_rows_keep_order() -> None:
    in_flight = 0
    peak = 0
    finished: list[str] = []

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal in_flight, peak
        prompt = user_prompt(messages)
        in_flight += 1
        peak = max(peak, in_flight)
        # Later rows answer sooner, so completion order is the reverse of row order.
        await asyncio.sleep(0.01 * (10 - int(prompt)))
        in_flight -= 1
        finished.append(prompt)
        return ModelResponse(parts=[TextPart(f"row {prompt}")])

    df = pd.DataFrame({"n": range(10)})
    out = DFlow(model=FunctionModel(respond), concurrency=3).map_column(
        df, prompt="{n}", output_column="answer"
    )

    assert peak == 3
    assert finished != sorted(finished, key=int)
    assert out["answer"].tolist() == [f"row {i}" for i in range(10)]


def failing_on(bad: str) -> FunctionModel:
    def answer(prompt: str) -> str:
        if prompt == bad:
            raise RuntimeError(f"provider exploded on {prompt}")
        return prompt.upper()

    return text_model(answer)


def test_on_error_null_leaves_cell_empty_and_continues() -> None:
    df = pd.DataFrame({"review": ["a", "b", "c"]})

    with pytest.warns(RuntimeWarning, match="1 of 3 rows failed"):
        out = DFlow(model=failing_on("b")).map_column(
            df, prompt="{review}", output_column="x", on_error="null"
        )

    assert out["x"].isna().tolist() == [False, True, False]
    assert out["x"].dropna().tolist() == ["A", "C"]


def test_on_error_raise_raises_the_original_error() -> None:
    df = pd.DataFrame({"review": ["a", "b", "c"]})

    with pytest.raises(RuntimeError, match="provider exploded on b") as caught:
        DFlow(model=failing_on("b")).map_column(df, prompt="{review}", output_column="x")

    assert any("row 1" in note for note in caught.value.__notes__)


def test_unknown_error_policy_is_rejected() -> None:
    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(ValueError, match="on_error"):
        DFlow(model=failing_on("z")).map_column(
            df,
            prompt="{review}",
            output_column="x",
            on_error="ignore",  # type: ignore[arg-type]
        )


def test_empty_dataframe_returns_empty_with_zero_calls() -> None:
    model, calls = counting_model()
    df = pd.DataFrame({"review": pd.Series([], dtype=str)})

    out = DFlow(model=model).map_column(df, prompt="{review}", output_column="x")

    assert calls == []
    assert out.empty
    assert list(out.columns) == ["review", "x"]


def block_sdk(monkeypatch: pytest.MonkeyPatch, sdk: str, provider_modules: list[str]) -> None:
    """Make `sdk` unimportable, as if its extra were not installed."""
    monkeypatch.setitem(sys.modules, sdk, None)
    for name in list(sys.modules):
        if any(name == m or name.startswith(m + ".") for m in provider_modules):
            monkeypatch.delitem(sys.modules, name)


@pytest.mark.parametrize(
    ("model", "sdk", "provider_modules", "extra"),
    [
        (
            "anthropic:claude-haiku-5-5",
            "anthropic",
            ["pydantic_ai.providers.anthropic", "pydantic_ai.models.anthropic"],
            "anthropic",
        ),
        (
            "openrouter:openai/gpt-6-luna",
            "openai",
            ["pydantic_ai.providers.openrouter", "pydantic_ai.providers.openai"],
            "openrouter",
        ),
        (
            "ollama:llama3.2",
            "openai",
            ["pydantic_ai.providers.ollama", "pydantic_ai.providers.openai"],
            "openai",
        ),
    ],
)
def test_missing_provider_sdk_names_the_install_command(
    monkeypatch: pytest.MonkeyPatch, model: str, sdk: str, provider_modules: list[str], extra: str
) -> None:
    block_sdk(monkeypatch, sdk, provider_modules)
    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(ImportError, match=re.escape(f'pip install "dflow-llm[{extra}]"')):
        DFlow(model=model).map_column(df, prompt="{review}", output_column="x")


async def test_amap_column_works_inside_a_running_loop() -> None:
    df = pd.DataFrame({"review": ["a", "b"]})
    flow = DFlow(model=text_model(str.upper))

    out = await flow.amap_column(df, prompt="{review}", output_column="x")

    assert out["x"].tolist() == ["A", "B"]


async def test_sync_call_works_inside_a_running_loop_as_in_a_notebook() -> None:
    df = pd.DataFrame({"review": ["a", "b"]})
    flow = DFlow(model=text_model(str.upper))

    out = flow.map_column(df, prompt="{review}", output_column="x")
    estimate = flow.estimate(df, prompt="{review}")

    assert out["x"].tolist() == ["A", "B"]
    assert estimate.sampled == 2
    assert flow.usage.rows == 4


async def test_sync_call_inside_a_running_loop_raises_the_row_error_with_its_note() -> None:
    def refuse(prompt: str) -> str:
        raise ValueError("model said no")

    with pytest.raises(ValueError, match="model said no") as raised:
        DFlow(model=text_model(refuse)).map_column(
            pd.DataFrame({"review": ["a"]}), prompt="{review}", output_column="x"
        )

    assert any("row 0" in note for note in raised.value.__notes__)


async def test_sync_call_inside_a_running_loop_warns_at_the_callers_line() -> None:
    def refuse(prompt: str) -> str:
        raise ValueError("model said no")

    with pytest.warns(RuntimeWarning, match="1 of 1 rows failed") as caught:
        DFlow(model=text_model(refuse)).map_column(
            pd.DataFrame({"review": ["a"]}), prompt="{review}", output_column="x", on_error="null"
        )

    assert caught[0].filename == __file__


def test_per_call_model_overrides_the_default() -> None:
    default, default_calls = counting_model()
    df = pd.DataFrame({"review": ["a"]})

    out = DFlow(model=default).map_column(
        df, prompt="{review}", output_column="x", model=text_model(lambda p: "override")
    )

    assert out["x"].tolist() == ["override"]
    assert default_calls == []


def test_two_steps_chain_with_pipe() -> None:
    seen: list[str] = []

    def answer(prompt: str) -> str:
        seen.append(prompt)
        return "fr:" + prompt if prompt.startswith("Translate") else "summary"

    flow = DFlow(model=text_model(answer))
    df = pd.DataFrame({"review": ["long text"]})

    out = df.pipe(flow.map_column, prompt="Summarise {review}", output_column="summary").pipe(
        flow.map_column, prompt="Translate {summary}", output_column="french"
    )

    assert seen == ["Summarise long text", "Translate summary"]
    assert out["french"].tolist() == ["fr:Translate summary"]


def test_raised_error_keeps_its_own_cause() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        try:
            raise ConnectionError("socket closed")
        except ConnectionError as low_level:
            raise RuntimeError("request failed") from low_level

    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(RuntimeError, match="request failed") as caught:
        DFlow(model=FunctionModel(respond)).map_column(df, prompt="{review}", output_column="x")

    assert isinstance(caught.value.__cause__, ConnectionError)


def test_setup_error_is_raised_even_when_failed_rows_are_left_empty() -> None:
    def answer(prompt: str) -> str:
        raise UserError("this model cannot do what was asked")

    df = pd.DataFrame({"review": ["a", "b", "c"]})

    with pytest.raises(UserError, match="cannot do what was asked"):
        DFlow(model=text_model(answer)).map_column(
            df, prompt="{review}", output_column="x", on_error="null"
        )


def test_decision_model_question_error_points_to_system_prompt() -> None:
    def answer(prompt: str) -> str:
        raise UserError(
            "Output field 'response' asks the model nothing. A `system_prompt` will not do: "
            "a decision model is told what was said, not what to ask."
        )

    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(UserError) as caught:
        DFlow(model=text_model(answer)).map_column(
            df, prompt="{review}", output_column="x", output_type=str
        )

    assert any("system_prompt=" in note for note in caught.value.__notes__)


def peak_in_flight(flow: DFlow, rows: int, **call: Any) -> int:
    in_flight = 0
    peak = 0

    async def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1
        return ModelResponse(parts=[TextPart("ok")])

    df = pd.DataFrame({"n": range(rows)})
    flow.map_column(df, prompt="{n}", output_column="x", model=FunctionModel(respond), **call)
    return peak


def test_per_call_concurrency_overrides_the_default() -> None:
    flow = DFlow(model="test", concurrency=8)

    assert peak_in_flight(flow, rows=10, concurrency=2) == 2
    assert peak_in_flight(flow, rows=10) == 8


def test_per_call_concurrency_must_be_positive() -> None:
    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(ValueError, match="concurrency"):
        DFlow(model="test").map_column(df, prompt="{review}", output_column="x", concurrency=0)


def test_empty_cells_render_as_empty_text_not_nan() -> None:
    seen: list[str] = []

    def answer(prompt: str) -> str:
        seen.append(prompt)
        return "ok"

    df = pd.DataFrame({"note": ["late", None], "price": [1.5, float("nan")]})
    DFlow(model=text_model(answer)).map_column(
        df, prompt="note=[{note}] price=[{price}]", output_column="x"
    )

    assert sorted(seen) == ["note=[] price=[]", "note=[late] price=[1.5]"]


def prompts_sent(df: pd.DataFrame, template: str) -> list[str]:
    model, calls = counting_model()
    DFlow(model=model, concurrency=1).map_column(df, prompt=template, output_column="x")
    return calls


def test_misspelled_placeholder_suggests_the_column() -> None:
    df = pd.DataFrame({"review": ["a"]})

    with pytest.raises(ValueError, match=r"Did you mean \{review\}"):
        prompts_sent(df, "Summarise: {reveiw}")


def test_json_in_the_prompt_needs_no_escaping() -> None:
    df = pd.DataFrame({"review": ["good"]})
    template = 'Reply as {"label": "...", "meta": {"lang": "en"}} for: {review}'

    assert prompts_sent(df, template) == [
        'Reply as {"label": "...", "meta": {"lang": "en"}} for: good'
    ]


def test_placeholder_inside_nested_json_is_filled() -> None:
    df = pd.DataFrame({"review": ["good"]})

    assert prompts_sent(df, '{"a": {"b": {"text": "{review}"}}}') == [
        '{"a": {"b": {"text": "good"}}}'
    ]


@pytest.mark.parametrize(
    ("template", "sent"),
    [
        ("Return {} if unsure: {review}", "Return {} if unsure: good"),
        ("a } b { c {review}", "a } b { c good"),
        ("literal {{review}} then {review}", "literal {review} then good"),
    ],
)
def test_braces_that_are_not_placeholders_stay_as_written(template: str, sent: str) -> None:
    df = pd.DataFrame({"review": ["good"]})

    assert prompts_sent(df, template) == [sent]


def test_braces_in_cell_values_are_not_interpreted() -> None:
    df = pd.DataFrame({"payload": ['{"user": "{name}"}'], "name": ["ann"]})

    assert prompts_sent(df, "Data: {payload}") == ['Data: {"user": "{name}"}']


def test_format_spec_and_column_names_with_spaces() -> None:
    df = pd.DataFrame({"unit price": [1.5, float("nan")]})

    assert prompts_sent(df, "costs {unit price:.2f}") == ["costs 1.50", "costs "]


def test_unsupported_frame_type_is_rejected() -> None:
    with pytest.raises(TypeError, match="pandas or polars DataFrame"):
        DFlow(model="test").map_column(
            [{"review": "a"}],  # type: ignore[arg-type]
            prompt="{review}",
            output_column="x",
        )


def test_the_frame_can_be_passed_by_name() -> None:
    model, _calls = counting_model()

    out = DFlow(model=model).map_column(
        df=pd.DataFrame({"review": ["a"]}), prompt="{review}", output_column="x"
    )

    assert list(out.columns) == ["review", "x"]
