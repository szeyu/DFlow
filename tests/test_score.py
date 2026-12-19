from collections.abc import Mapping
from typing import Literal

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow, Score

Sentiment = Literal["positive", "negative", "neutral"]


def guesser(answers: Mapping[str, object]) -> tuple[FunctionModel, list[str]]:
    """Answers each review from a lookup; raises for a review that is not in it."""
    seen: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        review = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        seen.append(review)
        answer = answers[review]
        if info.output_tools:
            return ModelResponse(
                parts=[ToolCallPart(info.output_tools[0].name, {"response": answer})]
            )
        return ModelResponse(parts=[TextPart(str(answer))])

    return FunctionModel(respond, model_name="guesser"), seen


LABELLED = pd.DataFrame(
    {
        "review": ["great", "awful", "fine", "meh"],
        "label": ["positive", "negative", "neutral", "neutral"],
    }
)
ANSWERS = {"great": "positive", "awful": "negative", "fine": "positive", "meh": "neutral"}


def test_score_counts_the_answers_that_match_yours() -> None:
    model, _seen = guesser(ANSWERS)

    score = DFlow(model=model).score(
        LABELLED, prompt="{review}", expected="label", output_type=Sentiment
    )

    assert isinstance(score, Score)
    assert (score.rows, score.matched, score.accuracy) == (4, 3, 0.75)
    assert str(score) == "3 of 4 match (75%)"


def test_misses_shows_each_wrong_row_with_both_answers() -> None:
    model, _seen = guesser(ANSWERS)

    score = DFlow(model=model).score(
        LABELLED, prompt="{review}", expected="label", output_type=Sentiment
    )

    assert score.misses.to_dict("records") == [
        {"review": "fine", "label": "neutral", "answer": "positive"}
    ]


def test_text_is_compared_without_minding_case_or_spaces() -> None:
    model, _seen = guesser({"great": " Positive ", "awful": "NEGATIVE"})

    score = DFlow(model=model).score(LABELLED.head(2), prompt="{review}", expected="label")

    assert score.matched == 2


def test_yes_no_and_number_answers_are_scored() -> None:
    df = pd.DataFrame({"review": ["a", "b"], "complaint": [True, False], "stars": [5, 1]})
    yes_no, _ = guesser({"a": True, "b": True})
    numbers, _ = guesser({"a": 5, "b": 2})

    assert (
        DFlow(model=yes_no)
        .score(df, prompt="{review}", expected="complaint", output_type=bool)
        .matched
        == 1
    )
    assert (
        DFlow(model=numbers).score(df, prompt="{review}", expected="stars", output_type=int).matched
        == 1
    )


def test_rows_you_did_not_label_are_left_out_and_not_sent() -> None:
    df = pd.DataFrame(
        {"review": ["great", "awful", "fine"], "label": ["positive", None, "neutral"]}
    )
    model, seen = guesser(ANSWERS)

    score = DFlow(model=model).score(df, prompt="{review}", expected="label", output_type=Sentiment)

    assert (score.rows, score.matched, score.skipped) == (2, 1, 1)
    assert sorted(seen) == ["fine", "great"]
    assert str(score) == "1 of 2 match (50%), 1 row without an expected answer left out"


def test_a_row_that_fails_counts_as_a_miss_when_errors_are_nulled() -> None:
    model, _seen = guesser({"great": "positive"})

    with pytest.warns(RuntimeWarning):
        score = DFlow(model=model).score(
            LABELLED.head(2),
            prompt="{review}",
            expected="label",
            output_type=Sentiment,
            on_error="null",
        )

    assert (score.rows, score.matched) == (2, 1)


def test_the_answer_column_can_be_named_and_an_unknown_expected_column_is_an_error() -> None:
    model, _seen = guesser(ANSWERS)
    flow = DFlow(model=model)

    score = flow.score(
        LABELLED, prompt="{review}", expected="label", output_type=Sentiment, answer_column="got"
    )
    assert "got" in score.misses.columns

    with pytest.raises(ValueError, match="lable.*label"):
        flow.score(LABELLED, prompt="{review}", expected="lable")


async def test_async_form_and_polars() -> None:
    pl = pytest.importorskip("polars")
    model, _seen = guesser(ANSWERS)

    score = await DFlow(model=model).ascore(
        pl.DataFrame(LABELLED.to_dict("list")),
        prompt="{review}",
        expected="label",
        output_type=Sentiment,
    )

    assert score.matched == 3
    assert isinstance(score.misses, pl.DataFrame)
    assert score.misses["answer"].to_list() == ["positive"]
