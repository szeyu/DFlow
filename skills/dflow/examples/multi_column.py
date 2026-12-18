"""Fill several columns from one call per row, then chain a second step with df.pipe.

Run: uv run --extra openai skills/dflow/examples/multi_column.py
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()


class ReviewFacts(BaseModel):
    product: str = Field(description="The product being reviewed")
    stars: int = Field(ge=1, le=5, description="Star rating implied by the review")
    complaint: bool = Field(description="True if the review contains a complaint")


df = pd.DataFrame(
    {
        "review": [
            "The desk lamp is bright and sturdy, five stars.",
            "Chair arrived broken and support never replied.",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
out = df.pipe(
    flow.map_columns, prompt="Extract facts from: {review}", output_type=ReviewFacts
).pipe(
    flow.map_column,
    prompt="A customer gave {product} {stars} stars. Should support follow up?",
    output_column="follow_up",
    output_type=Literal["yes", "no"],
)
print(out)
