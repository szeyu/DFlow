# DFlow

Add LLM-generated columns to a pandas DataFrame, one model call per row, from a prompt template
that names other columns.

Labelling, extracting or summarising rows with an LLM usually means writing the same loop each
time: format a prompt per row, call a provider SDK, run calls concurrently with a cap on
how many are in flight, validate the answers and decide what to do when a row fails. DFlow does that in one call
and uses [Pydantic AI](https://pydantic.dev/docs/ai/) for the model calls, so any model Pydantic
AI supports works.

```python
df = flow.map_column(
    df,
    prompt="Sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

Before:

| | review |
|---|---|
| 0 | The food was amazing! |
| 1 | Service was slow. |
| 2 | I live in Malaysia. |

After (values depend on the model):

| | review | sentiment |
|---|---|---|
| 0 | The food was amazing! | positive |
| 1 | Service was slow. | negative |
| 2 | I live in Malaysia. | neutral |

## Install

DFlow is not on PyPI yet. Until the first release, install from a clone of this repository:

```bash
pip install ".[openai]"
```

Once released, install the extra for the provider you use. The bare package installs no
provider SDK.

| You use | Install |
|---|---|
| OpenAI (`openai:`) | `pip install "dflow-llm[openai]"` |
| Anthropic (`anthropic:`) | `pip install "dflow-llm[anthropic]"` |
| Google Gemini (`google:`) | `pip install "dflow-llm[google]"` |
| OpenRouter (`openrouter:`) | `pip install "dflow-llm[openrouter]"` |
| Ollama (`ollama:`) | `pip install "dflow-llm[openai]"` |
| TypeSafe Jev (`typesafe:`) | `pip install "dflow-llm[typesafe]"` |
| All of the above | `pip install "dflow-llm[all]"` |

With uv, use `uv add "dflow-llm[openai]"`. If the SDK for a model is missing, DFlow raises an
`ImportError` that names the extra to install.

Python 3.11 to 3.14. The test suite has been run on 3.11 and 3.14; CI runs 3.11, 3.12, 3.13 and
3.14.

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
- Calls run concurrently, at most `concurrency` at a time (default 8):
  `DFlow(model=..., concurrency=4)`.
- `system_prompt="..."` sets instructions for every row; `model=` on a call overrides the
  default for that call.

## Typed output

`output_type` takes anything Pydantic AI accepts as an output type. The answer is validated, and
the model is asked again if it does not fit.

```python
from typing import Literal

df = flow.map_column(
    df,
    prompt="Classify the sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

`int`, `float` and `bool` give numeric and boolean columns.

## Several columns from one call

`map_columns` takes a pydantic model and adds one column per field.

```python
from pydantic import BaseModel, Field


class ReviewFacts(BaseModel):
    product: str = Field(description="The product being reviewed")
    stars: int = Field(ge=1, le=5)
    complaint: bool


df = pd.DataFrame({"review": ["The desk lamp is bright and sturdy, five stars."]})
df = flow.map_columns(df, prompt="Extract facts from: {review}", output_type=ReviewFacts)
# columns: review, product, stars, complaint
```

Pass `prefix="facts_"` to name the new columns `facts_product`, and so on.

## Chaining with `pipe`

The DataFrame is the first argument, so steps chain with `DataFrame.pipe`. A later prompt can use
a column an earlier step created.

```python
df = df.pipe(
    flow.map_column, prompt="Summarise in one sentence: {review}", output_column="summary"
).pipe(flow.map_column, prompt="Translate to French: {summary}", output_column="summary_fr")
```

## Notebooks

Jupyter already runs an event loop, so use the async variants there:

```python
df = await flow.amap_column(df, prompt="Summarise: {review}", output_column="summary")
df = await flow.amap_columns(df, prompt="Extract facts from: {review}", output_type=ReviewFacts)
```

Calling `map_column` inside a running loop raises a `RuntimeError` that points to `amap_column`.

## When a row fails

- `on_error="raise"` (default): the first failure is raised with a note giving the row position,
  and the remaining calls are cancelled.
- `on_error="null"`: failed rows are left empty and a `RuntimeWarning` says how many failed.

```python
df = flow.map_column(df, prompt="{review}", output_column="summary", on_error="null")
```

## Providers

`model` is a Pydantic AI model string, `provider:model-name`, or a Pydantic AI `Model` object.
DFlow passes it to Pydantic AI unchanged. Model names change often; check the
[Pydantic AI model list](https://pydantic.dev/models/).

| Model string | Key / setting | Extra |
|---|---|---|
| `openai:gpt-6-luna` | `OPENAI_API_KEY` | `openai` |
| `anthropic:claude-haiku-4-5` | `ANTHROPIC_API_KEY` | `anthropic` |
| `google:gemini-3.5-flash-lite` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `google` |
| `openrouter:openai/gpt-5.2` | `OPENROUTER_API_KEY` | `openrouter` |
| `ollama:<model>` | `OLLAMA_BASE_URL` (your Ollama server's OpenAI-compatible URL) | `openai` |
| `typesafe:jev-latest` | `TYPESAFE_API_KEY` | `typesafe` |

`.env.example` lists these variables. To pass a key in code instead, key it by the model-string
prefix: `DFlow(model="anthropic:claude-haiku-4-5", api_keys={"anthropic": "sk-..."})`.

TypeSafe's Jev is a decision model: it answers typed questions and does not write free text.
Use it with a `Literal` or pydantic `output_type`; with the default `str` output the call fails.

For tests, use Pydantic AI's test models; no key or network needed:

```python
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel


def respond(messages, info):
    return ModelResponse(parts=[TextPart("stub")])


df = DFlow(model=FunctionModel(respond)).map_column(df, prompt="{review}", output_column="x")
```

`DFlow(model="test")` uses Pydantic AI's `TestModel`, which returns placeholder data.

When stderr is a terminal, Pydantic AI prints a banner once per process, and it checks for
updates once a day.
Set `PYDANTIC_AI_NO_BANNER=1` and `PYDANTIC_AI_NO_VERSION_CHECK=1` to turn these off.

## Coding agent skill

[`skills/dflow/`](skills/dflow/SKILL.md) is an agent skill that teaches a coding agent to write
correct DFlow calls: extras, model strings, typed and multi-column output, chaining, notebooks,
error handling and common mistakes. For Claude Code, copy the folder into your project's
`.claude/skills/` directory (or `~/.claude/skills/` for all projects). Other agents that read
`SKILL.md` files can use the same folder.

The skill's examples run offline with `DFLOW_MODEL=test`:

```bash
DFLOW_MODEL=test uv run skills/dflow/examples/typed_labels.py
```

## Development

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
just setup          # create .venv with dev tools (no provider SDKs)
just test           # offline tests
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
   `dflow-llm` project already belongs to you, add a publisher on the project's settings page) with:
   project name `dflow-llm`, owner `szeyu`, repository `DFlow`, workflow `publish.yml`,
   environment `pypi`.
2. On GitHub, open the repository's Settings, then Environments, and create an environment named
   `pypi`. Optionally require a reviewer for it.

To release: bump `version` in `pyproject.toml`, push, then publish a GitHub release.

## Roadmap

- polars DataFrames
- a DataFrame accessor style, e.g. `df.dflow.map_column(...)`

## License

Apache License 2.0. See [LICENSE](LICENSE).
