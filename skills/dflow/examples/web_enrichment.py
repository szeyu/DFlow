"""Fill in facts the DataFrame does not have, by letting the model use the web.

Run: uv run --extra anthropic skills/dflow/examples/web_enrichment.py

web_search=True lets the model search for each row (up to three searches; pass a number for a
different limit). web_fetch=True lets it open pages, such as a link held in a column. Both are
the provider's own tools, so the model has to support them; decision models do not.

A row that searches uses thousands of input tokens and each search is billed by the provider,
so this script sets a token budget and prints what it used.
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, Field

from dflow import DFlow

load_dotenv()

flow = DFlow(
    model=os.environ.get("DFLOW_MODEL", "anthropic:claude-haiku-5-5"), token_budget=200_000
)


class Company(BaseModel):
    website: str = Field(description="The official website, as a bare domain like example.com")
    founded: int = Field(description="The year it was founded")
    kind: Literal["software", "hardware", "food", "retail", "other"]


companies = pd.DataFrame({"company": ["Pydantic", "Raspberry Pi"]})
found = flow.map_columns(
    companies, prompt="Look up this company: {company}", output_type=Company, web_search=True
)
print(found)

pages = pd.DataFrame({"link": ["https://www.python.org/about/"]})
read = flow.map_column(
    pages,
    prompt="Open {link} and say in one sentence what the page is about.",
    output_column="about",
    web_fetch=True,
)
print(read["about"][0])
print(flow.usage)
