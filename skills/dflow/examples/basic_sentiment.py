"""Add a free-text column. Run: uv run --extra openai skills/dflow/examples/basic_sentiment.py

Set OPENAI_API_KEY (or put it in .env). DFLOW_MODEL picks another model; DFLOW_MODEL=test runs
offline with Pydantic AI's TestModel, which returns placeholder text.
"""

import os

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]})

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
out = flow.map_column(
    df,
    prompt="In one short sentence, what is the sentiment of this review? {review}",
    output_column="sentiment",
)
print(out)
