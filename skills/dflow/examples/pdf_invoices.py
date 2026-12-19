"""Read a PDF in each row and pull typed fields out of it.

Run: uv run --extra anthropic skills/dflow/examples/pdf_invoices.py

Write {column:document} where the file should go in the prompt. A cell can hold a file path,
a web address or the PDF's bytes. The model has to be one that accepts documents.

This script writes two small invoices so it runs without any files of your own.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()


def invoice_pdf(*lines: str) -> bytes:
    """A one-page PDF with these lines of text."""
    text = "BT /F1 16 Tf 60 720 Td " + " ".join(f"({line}) Tj 0 -24 Td" for line in lines) + " ET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(text)} >>\nstream\n{text}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = "%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n"
    table_starts, size = len(out), len(objects) + 1
    table = "".join(f"{offset:010d} 00000 n \n" for offset in offsets)
    out += f"xref\n0 {size}\n0000000000 65535 f \n{table}"
    out += f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{table_starts}\n"
    return (out + "%%EOF\n").encode()


class Invoice(BaseModel):
    number: int = Field(description="The invoice number")
    customer: str = Field(description="Who the invoice is for")
    total: float = Field(description="The total due, as a number")


with tempfile.TemporaryDirectory() as folder:
    first = Path(folder) / "1042.pdf"
    first.write_bytes(
        invoice_pdf("Invoice 1042", "Customer: Northwind Traders", "Total due: 318.50 USD")
    )
    second = invoice_pdf("Invoice 1043", "Customer: Blue Harbor Cafe", "Total due: 72.00 USD")

    # One file path and one cell of raw bytes: both kinds work in the same column.
    invoices = pd.DataFrame({"file": [str(first), second]})

    flow = DFlow(model=os.environ.get("DFLOW_MODEL", "anthropic:claude-haiku-5-5"))
    out = flow.map_columns(
        invoices, prompt="Read this invoice: {file:document}", output_type=Invoice
    )

print(out.drop(columns="file"))
print(flow.last_run)
