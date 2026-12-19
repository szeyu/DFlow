import os
import sys
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow
from dflow._cli import main


def metered(refuse: str | None = None, name: str = "m") -> tuple[FunctionModel, list[str]]:
    """Every call uses 10 input tokens; a prompt equal to `refuse` raises."""
    sent: list[str] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = str(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        sent.append(prompt)
        if prompt == refuse:
            raise ValueError("model said no")
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2)
        )

    return FunctionModel(respond, model_name=name), sent


def test_the_command_line_makes_the_output_folder_before_any_row_is_paid_for(
    tmp_path: Path,
) -> None:
    reviews = tmp_path / "reviews.csv"
    reviews.write_text("review\ngood\nbad\n")
    out = tmp_path / "new" / "folder" / "out.csv"

    code = main(
        ["run", str(reviews), "--prompt", "{review}", "--model", "test", "--out", str(out)]
        + ["--quiet"]
    )

    assert code == 0
    assert len(pd.read_csv(out)) == 2


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX modes")
def test_the_command_line_refuses_an_output_it_cannot_write_before_reading_rows(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(SystemExit) as stopped:
            main(
                ["run", str(tmp_path / "missing.csv"), "--prompt", "{review}", "--model", "test"]
                + ["--out", str(locked / "out.csv")]
            )
    finally:
        locked.chmod(0o700)

    assert stopped.value.code == 1
    assert "cannot write" in capsys.readouterr().err


def test_last_run_after_a_compare_that_raises_covers_the_models_before_it() -> None:
    one, _ = metered(name="one")
    two, _ = metered(refuse="b", name="two")
    flow = DFlow(model=one, concurrency=1)
    df = pd.DataFrame({"review": ["a", "b", "c"], "label": ["ok", "ok", "ok"]})

    with pytest.raises(ValueError, match="model said no"):
        flow.compare(df, prompt="{review}", expected="label", models=[one, two])

    assert flow.last_run.rows == flow.usage.rows == 4


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="needs POSIX modes")
def test_a_cache_that_cannot_be_written_is_refused_before_any_call(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    model, sent = metered()
    try:
        with pytest.raises(OSError, match="cache"):
            DFlow(model=model, cache=locked / "answers.jsonl").map_column(
                pd.DataFrame({"review": ["a"]}), prompt="{review}", output_column="x"
            )
    finally:
        locked.chmod(0o700)

    assert sent == []


def test_a_cache_write_that_fails_midway_still_counts_the_row_and_raises_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dflow._cache import AnswerCache

    def full_disk(self: AnswerCache, prompt: str, value: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(AnswerCache, "store", full_disk)
    model, sent = metered()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl", concurrency=1)

    with pytest.raises(OSError, match="No space left"):
        flow.map_column(
            pd.DataFrame({"review": ["a", "b", "c"]}), prompt="{review}", output_column="x"
        )

    assert len(sent) == 1
    assert flow.last_run.rows == 1
