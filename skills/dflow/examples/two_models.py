"""Use a different model for each column.

Run: uv run --extra typesafe --extra anthropic skills/dflow/examples/two_models.py

A DFlow object holds one model and its settings, and every call returns a plain DataFrame, so
two of them chain with .pipe(). Here a decision model answers the yes/no question (cheap, and
it cannot answer off-list) and a generative model writes the reply. Each one counts its own
tokens.

Set DFLOW_JUDGE and DFLOW_WRITER to try other models; both can be "test" to run offline.
"""

import os

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

judge = DFlow(model=os.environ.get("DFLOW_JUDGE", "typesafe:jev-latest"), concurrency=16)
writer = DFlow(model=os.environ.get("DFLOW_WRITER", "anthropic:claude-haiku-5-5"))

df = pd.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Chair arrived broken and support never replied.",
        ]
    }
)

out = df.pipe(
    judge.map_column,
    prompt="{review}",
    output_column="is_complaint",
    output_type=bool,
    system_prompt="Is the customer complaining?",
).pipe(
    writer.map_column,
    prompt="Write a one-sentence reply to this customer review: {review}",
    output_column="reply",
)

print(out)
print("judge: ", judge.usage)
print("writer:", writer.usage)
