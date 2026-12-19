"""Run a large job at batch prices.

Run: uv run --extra anthropic skills/dflow/examples/batch_overnight.py

batch=True sends the rows through the provider's batch API. Providers charge less for it,
typically half, and answer later: often within minutes, sometimes hours. The call waits until
the answers are back, so this script can sit for a while. Keep it running.

Use a cache with it. Answers are written to the file as they arrive, so if the program stops,
running it again only asks for what is missing. A real script would use a fixed path such as
cache="answers.jsonl"; this one uses a temporary folder so it leaves nothing behind.

The model has to have a batch API. Decision models such as Jev do not.
"""

import os
import tempfile
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Service was slow.",
            "I live in Malaysia.",
            "Cold soup, rude waiter.",
        ]
    }
)

with tempfile.TemporaryDirectory() as folder:
    flow = DFlow(
        model=os.environ.get("DFLOW_MODEL", "anthropic:claude-haiku-5-5"),
        batch=True,
        cache=Path(folder) / "answers.jsonl",
    )

    started = time.perf_counter()
    print("Batch sent. Waiting for the provider...")
    out = flow.map_column(
        df,
        prompt="Sentiment of this review: {review}",
        output_column="sentiment",
        output_type=Literal["positive", "negative", "neutral"],
    )

print(out)
print(f"{time.perf_counter() - started:.0f} seconds, {flow.last_run}")
