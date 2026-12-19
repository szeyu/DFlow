"""Keep answers in a file so a long run can be resumed.

Run: uv run --extra openai skills/dflow/examples/resume_long_run.py

With cache=... every answer is written to the file as soon as it arrives. If the run stops
halfway, run the same code again and only the missing rows are sent to the model. Here the
second call finds every answer in the file and makes no model calls at all.

A real script would use a fixed path such as cache="answers.jsonl". This one uses a temporary
folder so it leaves nothing behind.
"""

import os
import tempfile
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]})

with tempfile.TemporaryDirectory() as folder:
    cache = Path(folder) / "answers.jsonl"
    flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"), cache=cache)

    for attempt in ("first run", "second run"):
        started = time.perf_counter()
        out = flow.map_column(
            df, prompt="Summarise in five words: {review}", output_column="summary"
        )
        print(f"{attempt}: {time.perf_counter() - started:.2f}s")

    print(f"answers stored: {len(cache.read_text().splitlines())}")
    print(out)
