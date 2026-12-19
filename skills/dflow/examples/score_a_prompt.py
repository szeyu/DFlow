"""Find out how good a prompt is before running it on everything.

Run: uv run --extra openai skills/dflow/examples/score_a_prompt.py

Label a few dozen rows by hand once. score() runs your prompt on them and counts how many of
the model's answers match yours. Change the prompt or the model and score again: now you know
whether the change helped, where it used to be a guess. score.misses shows the rows it got
wrong, which is where to look when improving the prompt.

Here the labels follow a house rule (escalate when more than $100 is at stake or a lawyer is
mentioned). The first prompt does not state the rule, the second does, and the third run keeps
the first prompt and adds five answered tickets as examples.
"""

import os
from typing import Literal

import pandas as pd
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

labelled = pd.DataFrame(
    {
        "ticket": [
            "I was charged $240 twice for the same order.",
            "The app logo looks blurry on my phone.",
            "Please refund the $15 delivery fee.",
            "My lawyer will be in touch about this contract.",
            "How do I change my password?",
            "You owe me $1,200 for the cancelled booking.",
            "The $30 voucher did not apply at checkout.",
            "This is the worst service ever, I am furious!!!",
            "We may take legal action over the data leak.",
            "Your site has been down all morning and I am losing patience.",
        ],
        "label": [
            "escalate", "normal", "normal", "escalate", "normal",
            "escalate", "normal", "normal", "escalate", "normal",
        ],
    }
)  # fmt: skip

Action = Literal["escalate", "normal"]
flow = DFlow(model=os.environ.get("DFLOW_MODEL", "openai:gpt-6-luna"))

prompts = {
    "without the rule": "Should this support ticket be escalated? {ticket}",
    "with the rule": (
        "Escalate a support ticket only when more than $100 is at stake or it mentions a "
        "lawyer or legal action. An angry tone alone is not a reason.\n\nTicket: {ticket}"
    ),
}

# A third way to get the rule across: no rule in the prompt, a few answered tickets instead.
# They must be different rows from the ones being scored.
examples = pd.DataFrame(
    {
        "ticket": [
            "Absolutely disgusting support, I have never been so angry.",
            "The $450 refund never arrived.",
            "I want my $20 back.",
            "Our solicitor has been informed.",
            "Nothing works today and I am fed up!",
        ],
        "label": ["normal", "escalate", "normal", "escalate", "normal"],
    }
)

runs = {
    "without the rule": {"prompt": prompts["without the rule"]},
    "with the rule": {"prompt": prompts["with the rule"]},
    "without the rule, five examples": {
        "prompt": prompts["without the rule"],
        "examples": examples,
    },
}

for name, options in runs.items():
    score = flow.score(labelled, expected="label", output_type=Action, **options)
    print(f"{name}: {score}")
    if len(score.misses):
        print(score.misses.to_string(index=False))
    print()

print(flow.usage)
