"""A long run: watch its progress, keep answers in a file, and see what it used.

Run: uv run --extra openai skills/dflow/examples/resume_long_run.py

With cache=... every answer is written to the file as soon as it arrives. If the run stops
halfway, run the same code again and only the missing rows are sent to the model. Here the
second call finds every answer in the file and makes no model calls at all.

progress=True shows rows finished while it runs (a tqdm bar if tqdm is installed). After each
call, flow.last_run holds the rows and tokens of that call and flow.usage the total.

A real script would use a fixed path such as cache="answers.jsonl". This one uses a temporary
folder so it leaves nothing behind.
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]})

with tempfile.TemporaryDirectory() as folder:
    cache = Path(folder) / "answers.jsonl"
    flow = DFlow(
        model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"), cache=cache, progress=True
    )

    for attempt in ("first run", "second run"):
        out = flow.map_column(
            df, prompt="Summarise in five words: {review}", output_column="summary"
        )
        print(f"{attempt}: {flow.last_run}")

    print(f"total: {flow.usage}")
    print(out)
