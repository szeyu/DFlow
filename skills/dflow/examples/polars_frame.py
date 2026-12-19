"""Use a polars DataFrame: polars in, polars out.

Run: uv run --extra openai --with polars skills/dflow/examples/polars_frame.py

Nothing changes in the call. Typed answers become typed polars columns: the bool field is a
Boolean column and the list field is a List(String) column.
"""

import os
from typing import Literal

import polars as pl
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()


class ReviewFacts(BaseModel):
    """Judge a customer review."""

    complaint: bool = Field(description="Is the customer complaining?")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Overall sentiment")
    topics: list[Literal["food", "delivery", "support", "furniture"]] = Field(
        description="Topics the review mentions"
    )


df = pl.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Chair arrived broken and support never replied.",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
out = flow.map_columns(df, prompt="{review}", output_type=ReviewFacts)
print(out)
