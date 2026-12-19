"""Check each answer against your own rules, and tidy it before it reaches the DataFrame.

Run: uv run --extra openai skills/dflow/examples/checked_answers.py

The answer type is a pydantic model, so pydantic's validators run on every answer:

  - a "before" validator tidies what the model wrote, here a currency written as "usd " or "$";
  - an "after" validator rejects an answer that breaks a rule, here a total that does not equal
    the sum of the line amounts. The model is told why and asked once more.

An answer that still fails is a failed row, so on_error decides what happens to it.
"""

import os

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator

from dflow import DFlow

load_dotenv()


class Order(BaseModel):
    """The amounts in an order message."""

    amounts: list[float] = Field(description="Each line amount, in the order given")
    total: float = Field(description="The total the customer has to pay")
    currency: str = Field(description="Three-letter currency code")

    @field_validator("currency", mode="before")
    @classmethod
    def tidy_currency(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return {"$": "USD", "RM": "MYR"}.get(value.strip(), value.strip().upper())

    @model_validator(mode="after")
    def total_is_the_sum(self) -> "Order":
        if abs(sum(self.amounts) - self.total) > 0.005:
            raise ValueError(f"total {self.total} is not the sum of the amounts {self.amounts}")
        return self


orders = pd.DataFrame(
    {
        "message": [
            "2 coffees at $4.50 each and a $3 muffin please.",
            "Nasi lemak RM 8.50, teh tarik RM 2.80, kuih RM 1.20.",
        ]
    }
)

flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))
out = flow.map_columns(orders, prompt="{message}", output_type=Order)

print(out.drop(columns="message"))
