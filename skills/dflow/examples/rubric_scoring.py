"""Score each row on a scale you describe in words.

Run: uv run --extra typesafe skills/dflow/examples/rubric_scoring.py

A rubric is an ordered scale with a description per level. The answer is the level number, so
the column can be sorted and compared, which a plain label cannot. A decision model such as
TypeSafe's Jev scores along the scale; general models read the descriptions and pick a level.

A rubric can be the whole answer (map_column) or one field among others (map_columns).
"""

import os
from typing import Annotated

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_ai import Rubric

from dflow import DFlow

load_dotenv()

Urgency = Rubric(
    {
        1: "It can wait a few days.",
        2: "It should be handled today.",
        3: "Money is at risk until someone acts.",
    },
    name="urgency",
    description="How urgent the ticket is.",
)


class Triage(BaseModel):
    """Judge a support ticket."""

    urgency: Annotated[int, Urgency]
    billing: bool = Field(description="Is the ticket about billing or payments?")


tickets = pd.DataFrame(
    {
        "ticket": [
            "Could you update the logo on the invoice template when you get a chance?",
            "Our payment run fails in an hour and finance is waiting on a fix.",
            "A customer cannot log in and has a demo this afternoon.",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "typesafe:jev-latest"))
out = flow.map_columns(tickets, prompt="{ticket}", output_type=Triage)

print(out.sort_values("urgency", ascending=False))
