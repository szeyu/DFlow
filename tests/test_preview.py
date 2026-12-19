from pathlib import Path

import pandas as pd
import pytest

from dflow import DFlow
from dflow._cli import main

DF = pd.DataFrame({"review": ["good", "bad", "fine", "meh"], "stars": [5, 1, 3, None]})


def test_preview_shows_the_first_prompts_without_calling_a_model() -> None:
    # A model string with no key set: resolving it would fail, so nothing may touch the model.
    flow = DFlow(model="openai:gpt-6-luna")

    shown = flow.preview(DF, prompt="{stars:.0f} stars: {review}")

    assert shown == ["5 stars: good", "1 stars: bad", "3 stars: fine"]
    assert flow.usage.rows == 0


def test_preview_takes_how_many_rows_to_show() -> None:
    flow = DFlow(model="test")

    assert flow.preview(DF, prompt="{review}", n=1) == ["good"]
    assert len(flow.preview(DF, prompt="{review}", n=10)) == 4


def test_preview_catches_a_misspelled_column() -> None:
    with pytest.raises(ValueError, match="Did you mean"):
        DFlow(model="test").preview(DF, prompt="{reveiw}")


def test_preview_names_an_image_and_reports_a_cell_it_cannot_use(tmp_path: Path) -> None:
    photo = tmp_path / "a.png"
    photo.write_bytes(b"\x89PNG\r\n\x1a\n")
    df = pd.DataFrame({"photo": [str(photo), str(tmp_path / "gone.png")]})

    first, second = DFlow(model="test").preview(df, prompt="Look: {photo:image}")

    assert first.startswith("Look: <image file:") and "a.png" in first
    assert "gone.png" in second and "not found" in second


def test_preview_works_on_polars() -> None:
    pl = pytest.importorskip("polars")

    assert DFlow(model="test").preview(pl.DataFrame({"a": ["x"]}), prompt="[{a}]") == ["[x]"]


def test_command_line_preview_prints_prompts_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source, out = tmp_path / "in.csv", tmp_path / "out.csv"
    DF.to_csv(source, index=False)

    code = main(["run", str(source), "--prompt", "Rate: {review}", "--out", str(out), "--preview"])

    assert code == 0
    assert "Rate: good" in capsys.readouterr().out
    assert not out.exists()
