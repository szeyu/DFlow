"""Get a short reason next to each answer.

Run: uv run --extra openai skills/dflow/examples/answer_with_reason.py

Ask for the reason as a second field. It costs a few more output tokens per row and tells you
why the model chose what it did, which is the quickest way to see what a prompt is missing.

Put the reason field first. The model writes fields in order, so it reasons before it picks,
which tends to give better picks than explaining a choice afterwards.
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()


class Triage(BaseModel):
    """Decide whether a support ticket needs to be escalated."""

    reason: str = Field(description="One short sentence on why")
    action: Literal["escalate", "normal"]


tickets = pd.DataFrame(
    {
        "ticket": [
            "I was charged $240 twice for the same order.",
            "This is the worst service ever, I am furious!!!",
            "How do I change my password?",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
out = flow.map_columns(tickets, prompt="{ticket}", output_type=Triage)

for ticket, action, reason in zip(out["ticket"], out["action"], out["reason"], strict=True):
    print(f"{action:9} {ticket}\n          {reason}\n")
