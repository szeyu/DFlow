"""What happens to a row that cannot be answered, wherever the problem shows up."""

import struct
import warnings
import zlib
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def png() -> bytes:
    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(bytes([0, 255, 0, 0])))
        + chunk(b"IEND", b"")
    )


def model(fail_on: str | None = None) -> tuple[FunctionModel, list[object]]:
    sent: list[object] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        prompt = next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart))
        sent.append(prompt)
        if prompt == fail_on:
            raise RuntimeError("provider exploded")
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond, model_name="failures"), sent


DF = pd.DataFrame({"review": ["a", "b", "c"]})


def test_failed_row_warning_points_at_the_callers_line() -> None:
    flow = DFlow(model=model(fail_on="b")[0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        flow.map_column(DF, prompt="{review}", output_column="x", on_error="null")

    assert [w.filename for w in caught if w.category is RuntimeWarning] == [__file__]


async def test_failed_row_warning_points_at_the_callers_line_when_awaited() -> None:
    flow = DFlow(model=model(fail_on="b")[0])

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        await flow.amap_column(DF, prompt="{review}", output_column="x", on_error="null")

    assert [w.filename for w in caught if w.category is RuntimeWarning] == [__file__]


def test_unusable_cell_is_an_empty_row_when_errors_are_nulled(tmp_path: Path) -> None:
    good, other = tmp_path / "a.png", tmp_path / "b.png"
    good.write_bytes(png())
    other.write_bytes(png())
    df = pd.DataFrame({"photo": [str(good), str(tmp_path / "gone.png"), str(other)]})
    fake, sent = model()

    with pytest.warns(RuntimeWarning, match=r"1 of 3 rows failed.*row 1.*gone\.png"):
        out = DFlow(model=fake).map_column(
            df, prompt="{photo:image}", output_column="x", on_error="null"
        )

    assert out["x"].isna().tolist() == [False, True, False]
    assert len(sent) == 2


def test_unusable_cell_raises_before_any_call_by_default(tmp_path: Path) -> None:
    good = tmp_path / "a.png"
    good.write_bytes(png())
    df = pd.DataFrame({"photo": [str(good), str(tmp_path / "gone.png")]})
    fake, sent = model()

    with pytest.raises(FileNotFoundError, match=r"gone\.png") as caught:
        DFlow(model=fake).map_column(df, prompt="{photo:image}", output_column="x")

    assert sent == []
    assert any("row 1" in note for note in caught.value.__notes__)


def test_when_no_row_can_be_built_it_is_a_setup_mistake_and_raises() -> None:
    fake, sent = model()

    with pytest.raises(ValueError, match="format"):
        DFlow(model=fake).map_column(DF, prompt="{review:.2f}", output_column="x", on_error="null")

    assert sent == []
