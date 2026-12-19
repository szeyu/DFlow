from pathlib import Path

import pandas as pd
import pytest

from dflow._cli import main


@pytest.fixture
def reviews(tmp_path: Path) -> Path:
    path = tmp_path / "reviews.csv"
    pd.DataFrame({"review": ["good", "bad"], "stars": [5, 1]}).to_csv(path, index=False)
    return path


def run(*args: object) -> int:
    return main([str(arg) for arg in args])


def test_adds_a_column_and_writes_the_file(reviews: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.csv"

    code = run("run", reviews, "--prompt", "{review}", "--out", out, "--model", "test")

    result = pd.read_csv(out)
    assert code == 0
    assert list(result.columns) == ["review", "stars", "answer"]
    assert result["answer"].tolist() == ["success (no tool calls)"] * 2


def test_column_name_and_labels(reviews: Path, tmp_path: Path) -> None:
    out = tmp_path / "out.csv"

    run(
        "run", reviews, "--prompt", "{review}", "--out", out, "--model", "test",
        "--column", "sentiment", "--labels", "positive,negative",
    )  # fmt: skip

    assert set(pd.read_csv(out)["sentiment"]) <= {"positive", "negative"}


@pytest.mark.parametrize(
    ("kind", "dtype"), [("int", "int64"), ("float", "float64"), ("bool", "bool")]
)
def test_type_sets_the_kind_of_answer(reviews: Path, tmp_path: Path, kind: str, dtype: str) -> None:
    out = tmp_path / "out.csv"

    run("run", reviews, "--prompt", "{review}", "--out", out, "--model", "test", "--type", kind)

    assert str(pd.read_csv(out)["answer"].dtype) == dtype


def test_reads_and_writes_json_lines(tmp_path: Path) -> None:
    source, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    pd.DataFrame({"review": ["good"]}).to_json(source, orient="records", lines=True)

    run("run", source, "--prompt", "{review}", "--out", out, "--model", "test")

    assert pd.read_json(out, lines=True)["answer"].tolist() == ["success (no tool calls)"]


def test_model_can_come_from_the_environment(
    reviews: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DFLOW_MODEL", "test")
    out = tmp_path / "out.csv"

    assert run("run", reviews, "--prompt", "{review}", "--out", out) == 0
    assert out.exists()


def test_prints_what_the_run_used(
    reviews: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run("run", reviews, "--prompt", "{review}", "--out", tmp_path / "o.csv", "--model", "test")

    assert "2 rows:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--prompt", "{revew}", "--model", "test"], "Did you mean {review}"),
        (["--prompt", "{review}"], "--model"),
        (["--prompt", "{review}", "--model", "test", "--type", "int", "--labels", "a,b"], "labels"),
    ],
)
def test_mistakes_are_one_plain_line_and_nothing_is_written(
    reviews: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    message: str,
) -> None:
    monkeypatch.delenv("DFLOW_MODEL", raising=False)
    out = tmp_path / "out.csv"

    with pytest.raises(SystemExit) as stopped:
        run("run", reviews, "--out", out, *args)

    assert stopped.value.code != 0
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_a_missing_input_file_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run(
            "run",
            tmp_path / "nope.csv",
            "--prompt",
            "x",
            "--out",
            tmp_path / "o.csv",
            "--model",
            "test",
        )  # noqa: E501

    assert "nope.csv" in capsys.readouterr().err


def test_an_unknown_file_type_is_reported(reviews: Path, tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit):
        run("run", reviews, "--prompt", "{review}", "--out", tmp_path / "o.docx", "--model", "test")

    assert ".csv" in capsys.readouterr().err


def test_estimate_prints_what_the_file_would_use_and_writes_nothing(
    reviews: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out.csv"

    code = run(
        "run", reviews, "--prompt", "{review}", "--out", out, "--model", "test", "--estimate"
    )

    assert code == 0
    assert "2 rows: about" in capsys.readouterr().out
    assert not out.exists()
