"""Every public method goes through one run path, so they agree on options and bookkeeping."""

import inspect
import signal
import subprocess
import sys
import textwrap
import time
from decimal import Decimal
from pathlib import Path

import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai.exceptions import UserError
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow

OPTIONS = {
    "system_prompt",
    "on_error",
    "model",
    "concurrency",
    "max_retries",
    "progress",
    "web_search",
    "web_fetch",
}


def metered(answer: str = "ok") -> tuple[FunctionModel, list[str]]:
    """Every call uses 10 input and 2 output tokens and costs a tenth of a cent."""
    sent: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(info.instructions or "")
        return ModelResponse(
            parts=[TextPart(answer)],
            usage=RequestUsage(input_tokens=10, output_tokens=2, cost=Decimal("0.001")),
        )

    return FunctionModel(respond, model_name="metered"), sent


HUNDRED = pd.DataFrame({"review": [f"review {i}" for i in range(100)]})
LABELLED = pd.DataFrame({"review": ["a", "b"], "label": ["ok", "no"]})


@pytest.mark.parametrize(
    ("method", "takes"),
    [
        ("amap_column", OPTIONS | {"examples"}),
        ("amap_columns", OPTIONS | {"examples"}),
        ("aestimate", OPTIONS | {"examples"}),
        ("ascore", OPTIONS | {"examples"}),
        ("acompare", (OPTIONS - {"model"}) | {"examples"}),
        ("afilter", OPTIONS),
    ],
)
def test_the_methods_take_the_same_options(method: str, takes: set[str]) -> None:
    parameters = set(inspect.signature(getattr(DFlow, method)).parameters)

    assert takes <= parameters
    assert (parameters & (OPTIONS | {"examples"})) == takes


def test_estimate_counts_only_rows_that_still_have_to_be_asked(tmp_path: Path) -> None:
    model, sent = metered()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")

    first = flow.estimate(HUNDRED, prompt="{review}")
    second = flow.estimate(HUNDRED, prompt="{review}")

    assert (first.calls, first.input_tokens) == (100, 1000)
    assert (second.calls, second.input_tokens) == (95, 950)
    assert len(sent) == 10


def test_estimate_with_everything_cached_asks_nothing_and_says_so(tmp_path: Path) -> None:
    model, sent = metered()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    few = HUNDRED.head(3)
    flow.map_column(few, prompt="{review}", output_column="x")

    estimate = flow.estimate(few, prompt="{review}")

    assert len(sent) == 3
    assert (estimate.calls, estimate.sampled) == (0, 0)
    assert str(estimate).endswith("(nothing is left to ask)")


def test_estimate_is_the_last_run() -> None:
    model, _sent = metered()
    flow = DFlow(model=model)
    flow.map_column(HUNDRED.head(3), prompt="{review}", output_column="x")

    flow.estimate(HUNDRED, prompt="{review}")

    assert flow.last_run.rows == 5


def test_the_full_run_does_not_pay_again_for_an_estimate_made_with_examples(
    tmp_path: Path,
) -> None:
    model, sent = metered()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    examples = pd.DataFrame({"review": ["fine"], "x": ["ok"]})
    ask = {"prompt": "{review}", "output_column": "x", "examples": examples}

    flow.estimate(HUNDRED, **ask)
    flow.map_column(HUNDRED, **ask)

    assert len(sent) == 100
    assert all("Examples of correct answers" in instructions for instructions in sent)


def test_estimate_with_examples_needs_to_know_the_answer_column() -> None:
    model, sent = metered()

    with pytest.raises(ValueError, match="output_column"):
        DFlow(model=model).estimate(HUNDRED, prompt="{review}", examples=LABELLED)
    assert sent == []


def test_score_refuses_to_write_answers_over_an_existing_column() -> None:
    model, sent = metered()
    df = pd.DataFrame({"review": ["a"], "answer": ["ok"]})

    with pytest.raises(ValueError, match="answer_column"):
        DFlow(model=model).score(df, prompt="{review}", expected="answer")

    score = DFlow(model=model).score(df, prompt="{review}", expected="answer", answer_column="got")
    assert score.matched == 1
    assert len(sent) == 1


def test_score_refuses_a_pydantic_output_type() -> None:
    class Facts(BaseModel):
        ok: bool

    model, sent = metered()

    with pytest.raises(TypeError, match="one field at a time"):
        DFlow(model=model).score(LABELLED, prompt="{review}", expected="label", output_type=Facts)
    assert sent == []


def test_compare_checks_every_model_before_paying_for_any() -> None:
    model, sent = metered()

    with pytest.raises((UserError, ValueError, ImportError)):
        DFlow(model=model).compare(
            LABELLED, prompt="{review}", expected="label", models=[model, "nosuch:model"]
        )
    assert sent == []


def test_compare_says_when_a_models_answers_came_from_the_cache(tmp_path: Path) -> None:
    model, _sent = metered()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    ask = {"prompt": "{review}", "expected": "label", "models": [model]}

    first, second = flow.compare(LABELLED, **ask), flow.compare(LABELLED, **ask)

    assert str(first).endswith("$0.002")
    assert str(second).endswith("from cache")


@pytest.mark.skipif(sys.platform == "win32", reason="sends a POSIX signal")
def test_one_ctrl_c_stops_a_sync_call_made_inside_asyncio_run(tmp_path: Path) -> None:
    script = tmp_path / "run.py"
    script.write_text(
        textwrap.dedent(
            """
            import asyncio, sys
            import pandas as pd
            from pydantic_ai.messages import ModelResponse, TextPart
            from pydantic_ai.models.function import FunctionModel
            from dflow import DFlow

            sent = []

            async def respond(messages, info):
                sent.append(1)
                await asyncio.sleep(0.3)
                return ModelResponse(parts=[TextPart("ok")])

            async def main():
                df = pd.DataFrame({"review": [f"r{i}" for i in range(40)]})
                flow = DFlow(model=FunctionModel(respond), concurrency=2)
                print("started", flush=True)
                flow.map_column(df, prompt="{review}", output_column="x")

            try:
                asyncio.run(main())
            except BaseException as exc:
                print("stopped", type(exc).__name__, len(sent), flush=True)
            else:
                print("finished", len(sent), flush=True)
            """
        )
    )
    process = subprocess.Popen(
        [sys.executable, str(script)], stdout=subprocess.PIPE, text=True, env=None
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "started"
    time.sleep(1.0)
    process.send_signal(signal.SIGINT)
    last = process.communicate(timeout=30)[0].strip().splitlines()[-1].split()

    assert last[0] == "stopped"
    assert int(last[-1]) < 40
