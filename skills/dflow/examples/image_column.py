"""Ask about images held in a column.

Run: uv run --extra openai skills/dflow/examples/image_column.py

Write {column:image} where the picture should go in the prompt. A cell can hold a file path, a
web address (https://...) or the image's bytes. The model has to be one that accepts images;
decision models such as TypeSafe's Jev only judge text.

This script draws three plain squares so it runs without any files of your own.
"""

import os
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()


def square(red: int, green: int, blue: int, size: int = 64) -> bytes:
    """A PNG of one flat colour."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes([red, green, blue]) * size
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(row * size))
        + chunk(b"IEND", b"")
    )


with tempfile.TemporaryDirectory() as folder:
    mug, plate = Path(folder) / "mug.png", Path(folder) / "plate.png"
    mug.write_bytes(square(220, 20, 20))
    plate.write_bytes(square(20, 60, 220))

    df = pd.DataFrame(
        {
            "item": ["mug", "plate", "bowl"],
            # Two file paths and one cell of raw bytes: both kinds work in the same column.
            "photo": [str(mug), str(plate), square(20, 180, 60)],
        }
    )

    flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
    out = flow.map_column(
        df,
        prompt="This is the {item}: {photo:image} What colour is it?",
        output_column="colour",
        output_type=Literal["red", "green", "blue", "yellow"],
    )

print(out[["item", "colour"]])
print(flow.last_run)
