"""Check the prompt, keep only the rows that matter, then spend on those.

Run: uv run --extra openai skills/dflow/examples/filter_then_reply.py

Three steps that belong together on a real dataset:
  1. preview() shows what would be sent, with no model call, so a wrong prompt costs nothing.
     estimate() then runs a few rows to predict the tokens and cost of the whole frame.
  2. filter() keeps the rows the model says yes to and adds no column.
  3. map_column() then writes a reply only for the rows that are left.

token_budget is a cap on what this DFlow object may spend in total. flow.usage shows what the
whole chain used, with an estimated cost when the model's price is known.
"""

import os

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Chair arrived broken and support never replied.",
            "I live in Malaysia.",
            "Cold soup, rude waiter.",
            "The food was amazing!",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"), token_budget=50_000)

question = "Is this customer complaining? {review}"
print("Would send:")
for prompt in flow.preview(df, prompt=question, n=2):
    print("  ", prompt)

# Five rows are really run to predict what the whole frame would use.
print("Expect:", flow.estimate(df, prompt=question, output_type=bool))

replies = df.pipe(flow.filter, prompt=question).pipe(
    flow.map_column,
    prompt="Write a one-sentence apology to this customer: {review}",
    output_column="reply",
)

print(replies)
# The repeated first review is asked once; the report counts it as "repeated".
print(flow.usage)
