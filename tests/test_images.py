import struct
import zlib
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai import BinaryContent, ImageUrl
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow


def png(red: int = 255) -> bytes:
    """A valid 1x1 PNG whose single pixel has this much red."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    pixel = zlib.compress(bytes([0, red, 0, 0]))
    return (
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", pixel) + chunk(b"IEND", b"")
    )


def seeing_model() -> tuple[FunctionModel, list[object]]:
    """Records what each call was sent: a string, or a list of text and image parts."""
    sent: list[object] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond, model_name="seeing"), sent


def test_image_file_is_sent_where_the_placeholder_sits(tmp_path: Path) -> None:
    photo = tmp_path / "chair.png"
    photo.write_bytes(png())
    df = pd.DataFrame({"name": ["chair"], "photo": [str(photo)]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(
        df, prompt="Product {name}: {photo:image} Is it damaged?", output_column="x"
    )

    before, image, after = sent[0]  # type: ignore[misc]
    assert (before, after) == ("Product chair: ", " Is it damaged?")
    assert isinstance(image, BinaryContent)
    assert (image.data, image.media_type) == (png(), "image/png")


def test_image_url_is_passed_as_a_url() -> None:
    df = pd.DataFrame({"photo": ["https://example.com/chair.jpg"]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(df, prompt="Describe {photo:image}", output_column="x")

    assert sent[0] == ["Describe ", ImageUrl(url="https://example.com/chair.jpg")]


def test_image_bytes_in_a_cell_are_sent_with_their_detected_type() -> None:
    df = pd.DataFrame({"photo": [png()]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(df, prompt="{photo:image}", output_column="x")

    (image,) = sent[0]  # type: ignore[misc]
    assert (image.data, image.media_type) == (png(), "image/png")


def test_bytes_that_are_not_a_known_image_are_rejected_before_any_call() -> None:
    df = pd.DataFrame({"photo": [b"not an image"]})
    model, sent = seeing_model()

    with pytest.raises(ValueError, match="PNG, JPEG, GIF or WebP") as caught:
        DFlow(model=model).map_column(df, prompt="{photo:image}", output_column="x")

    assert any("row 0" in note for note in caught.value.__notes__)

    assert sent == []


def test_missing_image_file_is_reported_before_any_call(tmp_path: Path) -> None:
    good = tmp_path / "a.png"
    good.write_bytes(png())
    df = pd.DataFrame({"photo": [str(good), str(tmp_path / "gone.png")]})
    model, sent = seeing_model()

    with pytest.raises(FileNotFoundError, match=r"gone\.png"):
        DFlow(model=model).map_column(df, prompt="{photo:image}", output_column="x")

    assert sent == []


def test_row_without_an_image_gets_the_text_alone(tmp_path: Path) -> None:
    df = pd.DataFrame({"photo": [None]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(df, prompt="Describe {photo:image} briefly", output_column="x")

    assert sent == ["Describe  briefly"]


def test_cached_answer_is_reused_until_the_image_changes(tmp_path: Path) -> None:
    photo = tmp_path / "chair.png"
    photo.write_bytes(png(red=255))
    df = pd.DataFrame({"photo": [str(photo)]})
    model, sent = seeing_model()
    flow = DFlow(model=model, cache=tmp_path / "answers.jsonl")

    flow.map_column(df, prompt="{photo:image}", output_column="x")
    flow.map_column(df, prompt="{photo:image}", output_column="x")
    assert len(sent) == 1

    photo.write_bytes(png(red=1) + b"\x00")
    flow.map_column(df, prompt="{photo:image}", output_column="x")
    assert len(sent) == 2


def test_images_work_from_a_polars_frame(tmp_path: Path) -> None:
    pl = pytest.importorskip("polars")
    photo = tmp_path / "chair.png"
    photo.write_bytes(png())
    model, sent = seeing_model()

    out = DFlow(model=model).map_column(
        pl.DataFrame({"photo": [str(photo)]}), prompt="{photo:image}", output_column="x"
    )

    assert out["x"].to_list() == ["ok"]
    assert isinstance(sent[0][0], BinaryContent)  # type: ignore[index]
