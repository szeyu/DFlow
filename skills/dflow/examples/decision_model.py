"""Label, yes/no, probability and multi-label columns from a decision model (TypeSafe's Jev).

Run: uv run --extra typesafe skills/dflow/examples/decision_model.py

A decision model answers typed questions about a text and writes no text. The prompt holds only
the text to judge; the questions are the field descriptions, or system_prompt for a single column.
The same code runs on a general model too: set DFLOW_MODEL to e.g. anthropic:claude-haiku-5-5.
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()

Topic = Literal["food", "delivery", "support", "furniture"]


class ReviewFacts(BaseModel):
    """Judge a customer review."""

    complaint: bool = Field(description="Is the customer complaining?")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Overall sentiment")
    anger: float = Field(ge=0, le=1, description="Is the customer angry?")
    topics: list[Topic] = Field(description="Which topics does the review mention?")


df = pd.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Chair arrived broken and support never replied.",
            "I live in Malaysia.",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "typesafe:jev-latest"))

# Several typed columns from one call per row.
facts = flow.map_columns(df, prompt="{review}", output_type=ReviewFacts)
print(facts)

# A single yes/no column: the question goes in system_prompt, the text in prompt.
urgent = flow.map_column(
    df,
    prompt="{review}",
    output_column="needs_reply",
    output_type=bool,
    system_prompt="Does this review need a reply from customer support?",
)
print(urgent)
