from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai import BinaryContent, DocumentUrl
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from dflow import DFlow

PDF = b"%PDF-1.4\n%fake but starts like a PDF\n"


def seeing_model() -> tuple[FunctionModel, list[object]]:
    sent: list[object] = []

    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        sent.append(next(p.content for p in messages[0].parts if isinstance(p, UserPromptPart)))
        return ModelResponse(parts=[TextPart("ok")])

    return FunctionModel(respond, model_name="reader"), sent


def test_pdf_file_is_sent_where_the_placeholder_sits(tmp_path: Path) -> None:
    invoice = tmp_path / "invoice.pdf"
    invoice.write_bytes(PDF)
    df = pd.DataFrame({"file": [str(invoice)]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(
        df, prompt="Invoice: {file:document} What is the total?", output_column="total"
    )

    before, document, after = sent[0]  # type: ignore[misc]
    assert (before, after) == ("Invoice: ", " What is the total?")
    assert isinstance(document, BinaryContent)
    assert (document.data, document.media_type) == (PDF, "application/pdf")


def test_document_url_is_passed_as_a_url() -> None:
    df = pd.DataFrame({"file": ["https://example.com/report.pdf"]})
    model, sent = seeing_model()

    DFlow(model=model).map_column(df, prompt="{file:document}", output_column="x")

    assert sent[0] == [DocumentUrl(url="https://example.com/report.pdf")]


def test_pdf_bytes_in_a_cell_are_sent_as_a_pdf() -> None:
    model, sent = seeing_model()

    DFlow(model=model).map_column(
        pd.DataFrame({"file": [PDF]}), prompt="{file:document}", output_column="x"
    )

    (document,) = sent[0]  # type: ignore[misc]
    assert document.media_type == "application/pdf"


def test_bytes_that_are_not_a_pdf_are_rejected_before_any_call() -> None:
    model, sent = seeing_model()

    with pytest.raises(ValueError, match="PDF"):
        DFlow(model=model).map_column(
            pd.DataFrame({"file": [b"hello"]}), prompt="{file:document}", output_column="x"
        )

    assert sent == []


def test_missing_document_is_reported_before_any_call(tmp_path: Path) -> None:
    model, sent = seeing_model()

    with pytest.raises(FileNotFoundError, match=r"document file not found.*gone\.pdf"):
        DFlow(model=model).map_column(
            pd.DataFrame({"file": [str(tmp_path / "gone.pdf")]}),
            prompt="{file:document}",
            output_column="x",
        )

    assert sent == []


def test_an_image_and_a_document_in_one_prompt(tmp_path: Path) -> None:
    invoice, photo = tmp_path / "invoice.pdf", tmp_path / "photo.png"
    invoice.write_bytes(PDF)
    photo.write_bytes(b"\x89PNG\r\n\x1a\n")
    df = pd.DataFrame({"file": [str(invoice)], "photo": [str(photo)]})
    model, sent = seeing_model()
    flow = DFlow(model=model)

    flow.map_column(df, prompt="{photo:image} vs {file:document}", output_column="x")

    assert [getattr(part, "media_type", part) for part in sent[0]] == [  # type: ignore[union-attr]
        "image/png",
        " vs ",
        "application/pdf",
    ]
    assert "<document file:" in flow.preview(df, prompt="{file:document}")[0]
