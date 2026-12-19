from pathlib import Path
from typing import Any, Literal

import pandas as pd
import pytest
from pydantic import BaseModel
from pydantic_ai import BinaryContent
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    TextPart,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow

Sentiment = Literal["positive", "negative"]
PNG = b"\x89PNG\r\n\x1a\n"


def recording_model(answer: object = "positive") -> tuple[FunctionModel, list[str]]:
    """Gives every row the same answer and records the instructions of each call."""
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen.append(info.instructions or "")
        if info.output_tools:
            args = answer if isinstance(answer, dict) else {"response": answer}
            return ModelResponse(parts=[ToolCallPart(info.output_tools[0].name, args)])
        return ModelResponse(parts=[TextPart(str(answer))])

    return FunctionModel(respond, model_name="recorder"), seen


DF = pd.DataFrame({"review": ["Lovely."]})
LABELLED = pd.DataFrame(
    {"review": ["Not bad at all.", "Never again."], "sentiment": ["positive", "negative"]}
)


def test_examples_show_the_model_each_filled_prompt_with_its_answer() -> None:
    model, seen = recording_model()

    DFlow(model=model).map_column(
        DF,
        prompt="Sentiment of: {review}",
        output_column="sentiment",
        output_type=Sentiment,
        system_prompt="You judge reviews.",
        examples=LABELLED,
    )

    assert seen == [
        "You judge reviews.\n\n"
        "Examples of correct answers:\n\n"
        "Input: Sentiment of: Not bad at all.\nAnswer: positive\n\n"
        "Input: Sentiment of: Never again.\nAnswer: negative"
    ]


def test_without_a_system_prompt_the_examples_stand_alone_and_none_means_no_change() -> None:
    model, seen = recording_model()
    flow = DFlow(model=model)

    flow.map_column(DF, prompt="{review}", output_column="sentiment", examples=LABELLED.head(1))
    flow.map_column(DF, prompt="{review} again", output_column="sentiment")

    assert seen == ["Examples of correct answers:\n\nInput: Not bad at all.\nAnswer: positive", ""]


def test_typed_columns_show_the_answer_as_one_object() -> None:
    class Facts(BaseModel):
        complaint: bool
        stars: int

    labelled = pd.DataFrame({"review": ["Never again."], "r_complaint": [True], "r_stars": [1]})
    model, seen = recording_model({"complaint": False, "stars": 5})

    DFlow(model=model).map_columns(
        DF, prompt="{review}", output_type=Facts, prefix="r_", examples=labelled
    )

    assert seen[0].endswith('Input: Never again.\nAnswer: {"complaint": true, "stars": 1}')


def test_score_reads_example_answers_from_the_expected_column() -> None:
    model, seen = recording_model()
    examples = LABELLED.rename(columns={"sentiment": "label"})
    held_out = pd.DataFrame({"review": ["Lovely."], "label": ["positive"]})

    score = DFlow(model=model).score(
        held_out, prompt="{review}", expected="label", output_type=Sentiment, examples=examples
    )

    assert score.matched == 1
    assert "Input: Never again.\nAnswer: negative" in seen[0]


def test_examples_missing_the_answer_column_or_an_answer_are_refused_before_any_call() -> None:
    model, seen = recording_model()
    flow = DFlow(model=model)

    with pytest.raises(ValueError, match="examples.*'sentiment'"):
        flow.map_column(
            DF, prompt="{review}", output_column="sentiment", examples=DF.assign(label="x")
        )
    with pytest.raises(ValueError, match="example row 1 has no answer"):
        flow.map_column(
            DF,
            prompt="{review}",
            output_column="sentiment",
            examples=LABELLED.assign(sentiment=["positive", None]),
        )
    assert seen == []


def test_examples_with_a_picture_travel_in_front_of_each_rows_own_picture() -> None:
    sent: list[list[object]] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        part = next(p for p in messages[0].parts if isinstance(p, UserPromptPart))
        sent.append([bytes(p.data) if isinstance(p, BinaryContent) else p for p in part.content])
        assert not info.instructions
        return ModelResponse(parts=[TextPart("blue")])

    red, blue = PNG + b"red", PNG + b"blue"
    examples = pd.DataFrame({"photo": [red], "colour": ["red"]})

    DFlow(model=FunctionModel(respond)).map_column(
        pd.DataFrame({"photo": [blue]}),
        prompt="{photo:image} What colour?",
        output_column="colour",
        examples=examples,
    )

    assert sent == [
        [
            "Examples of correct answers:\n\nInput: ",
            red,
            " What colour?\nAnswer: red\n\nNow answer this one.\n\n",
            blue,
            " What colour?",
        ]
    ]


def test_picture_examples_are_part_of_what_an_answer_is_cached_under(tmp_path: Path) -> None:
    model, seen = recording_model("blue")
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    ask: dict[str, Any] = {"prompt": "{photo:image} What colour?", "output_column": "colour"}
    photos = pd.DataFrame({"photo": [PNG + b"blue"]})
    one = pd.DataFrame({"photo": [PNG + b"red"], "colour": ["red"]})

    flow.map_column(photos, examples=one, **ask)
    flow.map_column(photos, examples=one, **ask)
    flow.map_column(photos, examples=one.assign(colour="crimson"), **ask)
    flow.map_column(photos, **ask)

    assert len(seen) == 3


def test_an_example_whose_file_is_missing_is_refused_before_any_call() -> None:
    model, seen = recording_model()
    examples = pd.DataFrame({"photo": ["no/such/file.png"], "colour": ["red"]})

    with pytest.raises(ValueError, match="example row 0 cannot be used"):
        DFlow(model=model).map_column(
            pd.DataFrame({"photo": [PNG]}),
            prompt="{photo:image} colour?",
            output_column="colour",
            examples=examples,
        )
    assert seen == []


def test_changing_the_examples_asks_again_instead_of_using_the_cache(tmp_path: Path) -> None:
    model, seen = recording_model()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")
    ask: dict[str, Any] = {"prompt": "{review}", "output_column": "sentiment"}

    flow.map_column(DF, examples=LABELLED.head(1), **ask)
    flow.map_column(DF, examples=LABELLED.head(1), **ask)
    flow.map_column(DF, examples=LABELLED, **ask)

    assert len(seen) == 2


async def test_polars_examples_and_the_async_form() -> None:
    pl = pytest.importorskip("polars")
    model, seen = recording_model()

    await DFlow(model=model).amap_column(
        pl.DataFrame({"review": ["Lovely."]}),
        prompt="{review}",
        output_column="sentiment",
        examples=pl.DataFrame(LABELLED.to_dict("list")),
    )

    assert "Input: Never again.\nAnswer: negative" in seen[0]
