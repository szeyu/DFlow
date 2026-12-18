"""Constrain answers to a fixed label set.

Run: uv run --extra openai skills/dflow/examples/typed_labels.py

With output_type=Literal[...] every cell is one of the labels: Pydantic AI validates the answer
and asks the model again if it is off-list.
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]})

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"), concurrency=4)
out = flow.map_column(
    df,
    prompt="Classify the sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
    system_prompt="You label customer reviews.",
    on_error="null",
)
print(out)
