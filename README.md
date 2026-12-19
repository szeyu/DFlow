# DFlow

Add LLM-generated columns to a pandas DataFrame: one model call per row, from a prompt template
that names other columns, with answers checked against the types you ask for.

```python
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from dflow import DFlow

Topic = Literal["food", "delivery", "support", "furniture"]


class ReviewFacts(BaseModel):
    """Judge a customer review."""

    complaint: bool = Field(description="Is the customer complaining?")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Overall sentiment")
    anger: float = Field(ge=0, le=1, description="Is the customer angry?")
    topics: list[Topic] = Field(description="Which topics does the review mention?")


df = pd.DataFrame(
    {
        "review": [
            "The food was amazing!",
            "Chair arrived broken and support never replied.",
            "I live in Malaysia.",
        ]
    }
)

flow = DFlow(model="typesafe:jev-latest")
df = flow.map_columns(df, prompt="{review}", output_type=ReviewFacts)
```

Result of a real run of the code above:

| review | complaint | sentiment | anger | topics |
|---|---|---|---|---|
| The food was amazing! | False | positive | 0.02 | [food] |
| Chair arrived broken and support never replied. | True | negative | 0.88 | [delivery, support, furniture] |
| I live in Malaysia. | False | neutral | 0.06 | [] |

One call per row filled four typed columns. Change the model string to
`anthropic:claude-haiku-5-5` or `openai:gpt-6-luna` and the same code runs on a different
provider.

## What it saves you from writing

Labelling, extracting or summarising rows with an LLM usually means writing the same loop each
time. DFlow covers these parts:

- Formatting a prompt per row, and failing before any paid call if the template names a column
  that does not exist.
- Calling the provider. Model calls go through [Pydantic AI](https://pydantic.dev/docs/ai/), so
  any model it supports works from a model string.
- Running rows concurrently with a cap, and putting answers back in the right rows.
- Validating each answer against a type, and asking the model again when it does not fit.
- Deciding what happens when a row fails.

## Install

Install the extra for the provider you use. The bare package installs no provider SDK.

| You use | Install |
|---|---|
| OpenAI (`openai:`) | `pip install "dflow-llm[openai]"` |
| Anthropic (`anthropic:`) | `pip install "dflow-llm[anthropic]"` |
| Google Gemini (`google:`) | `pip install "dflow-llm[google]"` |
| OpenRouter (`openrouter:`) | `pip install "dflow-llm[openrouter]"` |
| Ollama (`ollama:`) | `pip install "dflow-llm[openai]"` |
| TypeSafe Jev (`typesafe:`) | `pip install "dflow-llm[typesafe]"` |
| All of the above | `pip install "dflow-llm[all]"` |

The package is published as `dflow-llm` and imported as `dflow`. With uv, use
`uv add "dflow-llm[openai]"`. If the SDK for a model is missing, DFlow raises an `ImportError`
that names the extra to install.

Python 3.11 to 3.14; CI runs the tests on all four.

## Quickstart

Set the provider's key in the environment (see [Providers](#providers)), then:

```python
import pandas as pd
from dflow import DFlow

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]})

flow = DFlow(model="openai:gpt-6-luna")
df = flow.map_column(
    df,
    prompt="In one short sentence, what is the sentiment of this review? {review}",
    output_column="sentiment",
)
print(df)
```

- `{review}` refers to the `review` column. Any column can be used, several at once.
  A placeholder that is not a column raises `ValueError` before any model call.
  Write literal braces as `{{` and `}}`.
- `map_column` returns a new DataFrame. The input is not changed; index and row order are kept.
- An empty cell goes into the prompt as empty text.
- `system_prompt="..."` sets instructions for every row; `model=` on a call overrides the
  default for that call.

## Typed output

Without a type, a model answers a sentiment question with "Positive.", "Negative." or a whole
sentence. `output_type` fixes the answer to what you asked for: it is validated, and the model
is asked again if it does not fit.

```python
from typing import Literal

df = flow.map_column(
    df,
    prompt="Classify the sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

`output_type` takes anything Pydantic AI accepts as an output type. `int`, `float` and `bool`
give numeric and boolean columns.

## Several columns from one call

`map_column` adds one column and you name it. `map_columns` takes a pydantic model and adds one
column per field, from a single call per row, as in the example at the top.

```python
from pydantic import BaseModel, Field


class Extracted(BaseModel):
    product: str = Field(description="The product being reviewed")
    stars: int = Field(ge=1, le=5)


df = pd.DataFrame({"review": ["The desk lamp is bright and sturdy, five stars."]})
df = flow.map_columns(df, prompt="Extract facts from: {review}", output_type=Extracted)
# columns: review, product, stars
```

Pass `prefix="facts_"` to name the new columns `facts_product`, and so on.

## Chaining with `pipe`

The DataFrame is the first argument, so steps chain with `DataFrame.pipe`. A later prompt can use
a column an earlier step created, and each step can use its own model.

```python
df = df.pipe(
    flow.map_column, prompt="Summarise in one sentence: {review}", output_column="summary"
).pipe(flow.map_column, prompt="Translate to French: {summary}", output_column="summary_fr")
```

## Concurrency

At most `concurrency` calls are in flight at once. The default is 8. Set it for every call on
the object, or for one call:

```python
flow = DFlow(model="openai:gpt-6-luna", concurrency=4)
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary", concurrency=2)
```

This caps simultaneous calls, not calls per minute. Lower it if your provider rate-limits you.

## When a row fails

- `on_error="raise"` (default): the first failure is raised with a note giving the row position,
  and the remaining calls are cancelled.
- `on_error="null"`: failed rows are left empty and a `RuntimeWarning` says how many failed.

```python
df = flow.map_column(df, prompt="{review}", output_column="summary", on_error="null")
```

A mistake in the setup is raised with either setting, because it would fail every row the same
way: an output type the model does not support, a rejected API key, an unknown model name.

## Notebooks

Jupyter already runs an event loop, so use the async variants there:

```python
df = await flow.amap_column(df, prompt="Summarise: {review}", output_column="summary")
df = await flow.amap_columns(df, prompt="Extract facts from: {review}", output_type=Extracted)
```

Calling `map_column` inside a running loop raises a `RuntimeError` that points to `amap_column`.

## Providers

`model` is a Pydantic AI model string, `provider:model-name`, or a Pydantic AI `Model` object.
DFlow passes it to Pydantic AI unchanged. Model names change often; check the
[Pydantic AI model list](https://pydantic.dev/models/).

| Model string | Key / setting | Extra | Run live by this project |
|---|---|---|---|
| `anthropic:claude-haiku-5-5` | `ANTHROPIC_API_KEY` | `anthropic` | Yes |
| `typesafe:jev-latest` | `TYPESAFE_API_KEY` | `typesafe` | Yes |
| `openai:gpt-6-luna` | `OPENAI_API_KEY` | `openai` | Not yet |
| `google:gemini-3.5-flash-lite` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `google` | Not yet |
| `openrouter:openai/gpt-6-luna` | `OPENROUTER_API_KEY` | `openrouter` | Not yet |
| `ollama:<model>` | `OLLAMA_BASE_URL` (your Ollama server's OpenAI-compatible URL) | `openai` | Not yet |

"Not yet" means the install and the model string are checked offline, but no real call has been
made. `.env.example` lists these variables. To pass a key in code instead, key it by the
model-string prefix: `DFlow(model="anthropic:claude-haiku-5-5", api_keys={"anthropic": "sk-..."})`.

When stderr is a terminal, Pydantic AI prints a banner once per process, and it checks for
updates once a day. Set `PYDANTIC_AI_NO_BANNER=1` and `PYDANTIC_AI_NO_VERSION_CHECK=1` to turn
these off.

## Decision models

TypeSafe's Jev is a decision model: it answers typed questions about a text and does not write
text. It suits label, yes/no and score columns. Use a general model for summaries or anything
else that needs free text; both can be steps in the same chain.

| `output_type` | Jev answers with |
|---|---|
| `Literal[...]` or an `Enum` of two or more options | One of the options |
| `bool` | Yes or no |
| `float` bounded with `ge=0, le=1` | The probability of yes |
| `list[Literal[...]]` | Every option that applies |
| A pydantic model of the above | One column per field |
| `str`, `int`, or a model with a text field | Not supported; raised before anything is sent |

Put the text to judge in `prompt` and the question in `system_prompt`, or in each field's
description when you use `map_columns`:

```python
jev = DFlow(model="typesafe:jev-latest")
df = jev.map_column(
    df,
    prompt="{review}",
    output_column="complaint",
    output_type=bool,
    system_prompt="Is the customer complaining?",
)
```

A `bool` column needs the question in `system_prompt`; with the question only in `prompt`, Jev
has nothing to answer and the call raises. A `Literal` column works either way, because its
options say what is being asked.

## Testing your own code offline

Use Pydantic AI's test models as the model; no key or network needed:

```python
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel


def respond(messages, info):
    return ModelResponse(parts=[TextPart("stub")])


df = DFlow(model=FunctionModel(respond)).map_column(df, prompt="{review}", output_column="x")
```

`DFlow(model="test")` uses Pydantic AI's `TestModel`, which returns placeholder data.

## Coding agent skill

[`skills/dflow/`](skills/dflow/SKILL.md) is an agent skill that teaches a coding agent to write
correct DFlow calls: extras, model strings, typed and multi-column output, decision models,
chaining, notebooks, error handling and common mistakes. For Claude Code, copy the folder into
your project's `.claude/skills/` directory (or `~/.claude/skills/` for all projects). Other
agents that read `SKILL.md` files can use the same folder.

The skill's examples run offline with `DFLOW_MODEL=test`:

```bash
DFLOW_MODEL=test uv run skills/dflow/examples/typed_labels.py
```

## Limits

- pandas only.
- No automatic retry or backoff when a provider rate-limits you. The row fails and `on_error`
  decides what happens; lower `concurrency` to stay under a limit.
- Results are returned only when every row is done. If a long run is interrupted, finished rows
  are not kept.

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
just setup          # create .venv with dev tools (no provider SDKs)
just test           # offline tests; never makes a real call
just lint           # ruff check + format check
just fmt            # apply ruff fixes and formatting
just example test   # run the skill examples offline; `just example` uses a real model
just smoke          # one real model call; needs a key in the environment or .env
just check-install  # build the wheel and test the bare install and every extra in clean envs
just build          # sdist and wheel into dist/
```

## Releasing

Releases are published by `.github/workflows/publish.yml` when a GitHub release is published,
using PyPI Trusted Publishing, so no PyPI token is stored in the repository.

One-time setup:

1. On PyPI, open Account settings, then Publishing, and add a pending publisher (or, if the
   `dflow-llm` project already belongs to you, add a publisher on the project's settings page)
   with: project name `dflow-llm`, owner `szeyu`, repository `DFlow`, workflow `publish.yml`,
   environment `pypi`.
2. On GitHub, open the repository's Settings, then Environments, and create an environment named
   `pypi`. Optionally require a reviewer for it.

To release: bump `version` in `pyproject.toml`, push, then publish a GitHub release.

## Roadmap

- polars DataFrames
- retry with backoff on rate limits
- a DataFrame accessor style, e.g. `df.dflow.map_column(...)`

## License

Apache License 2.0. See [LICENSE](LICENSE).
