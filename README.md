<p align="center">
  <img src="https://raw.githubusercontent.com/szeyu/DFlow/main/assets/dflow-mascot.png" alt="A new table column with eyes, stepping in beside two existing columns" width="186">
</p>

<h1 align="center">DFlow</h1>

<p align="center">
  LLM-generated columns for your DataFrame.<br>
  One model call per row, with every answer checked against the type you ask for.
</p>

<p align="center">
  <a href="https://pypi.org/project/dflow-llm/"><img src="https://img.shields.io/pypi/v/dflow-llm" alt="PyPI version"></a>
  <a href="https://pypi.org/project/dflow-llm/"><img src="https://img.shields.io/pypi/pyversions/dflow-llm" alt="Python versions"></a>
  <a href="https://github.com/szeyu/DFlow/actions/workflows/ci.yml"><img src="https://github.com/szeyu/DFlow/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/szeyu/DFlow/blob/main/LICENSE"><img src="https://img.shields.io/pypi/l/dflow-llm" alt="License"></a>
</p>

```bash
pip install "dflow-llm[all]"
```

## Example

Describe the columns you want as a pydantic model, and DFlow fills them in from each row's text.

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

The result:

| review | complaint | sentiment | anger | topics |
|---|---|---|---|---|
| The food was amazing! | False | positive | 0.02 | [food] |
| Chair arrived broken and support never replied. | True | negative | 0.88 | [delivery, support, furniture] |
| I live in Malaysia. | False | neutral | 0.06 | [] |

That was one call per row for four typed columns. To use another provider, change the model
string to `anthropic:claude-haiku-5-5` or `openai:gpt-6-luna` and leave the rest as it is.

## Why use it

Labelling, extracting or summarising rows with an LLM usually means rewriting the same loop.
DFlow handles the parts of that loop that are easy to get wrong:

- Write `{review}` in a prompt and each row's value is filled in. A placeholder that names a
  missing column fails before any paid call.
- Model calls go through [Pydantic AI](https://pydantic.dev/docs/ai/), so OpenAI, Anthropic,
  Gemini, OpenRouter, Ollama and others work from a model string.
- Each answer is validated against the type you ask for, and the model is asked again when it
  does not fit.
- Rows run in parallel up to a cap, and answers land in the right rows.
- When a row fails you choose: stop there, or leave the cell empty and carry on.

## Install

`dflow-llm[all]` installs every supported provider. To install only one, pick its extra. A
plain `pip install dflow-llm` installs no provider SDK.

| You use | Install |
|---|---|
| Every provider | `pip install "dflow-llm[all]"` |
| OpenAI (`openai:`) | `pip install "dflow-llm[openai]"` |
| Anthropic (`anthropic:`) | `pip install "dflow-llm[anthropic]"` |
| Google Gemini (`google:`) | `pip install "dflow-llm[google]"` |
| OpenRouter (`openrouter:`) | `pip install "dflow-llm[openrouter]"` |
| Ollama (`ollama:`) | `pip install "dflow-llm[openai]"` |
| TypeSafe Jev (`typesafe:`) | `pip install "dflow-llm[typesafe]"` |

The package is published as `dflow-llm` and imported as `dflow`. It needs Python 3.11 or newer.
With uv, use `uv add "dflow-llm[all]"`. If a model's SDK is missing, the error names the extra
to install.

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

Output (the wording depends on the model):

| review | sentiment |
|---|---|
| The food was amazing! | The sentiment of this review is positive, expressing strong satisfaction with the food. |
| Service was slow. | The sentiment of this review is negative, as it expresses dissatisfaction with the service being slow. |
| I live in Malaysia. | I don't see a review in your message. Could you paste the text? ... |

### What you can write in a prompt

| You write | What the model gets |
|---|---|
| `{review}` | That row's value in the `review` column. Use any column, and several in one prompt. |
| `{price:.2f}`, `{amount:,}`, `{when:%d %b %Y}` | The value formatted, as in a Python f-string. |
| `{"label": "..."}` | Exactly that text. Braces that do not name a column are left alone, so JSON needs no escaping. |
| `{{review}}` | The literal text `{review}`. |
| `{reveiw}` | Nothing. A misspelled column raises `ValueError` before any model call and suggests the one you meant. |

An empty cell goes in as empty text, and braces inside your data are never interpreted.

### What you get back

- A new DataFrame. The input is unchanged, and index and row order are kept.
- If `output_column` names a column that already exists, its values are replaced, as with any
  DataFrame assignment.

Two options you will use often: `system_prompt="..."` sets instructions for every row, and
`model=` on a call overrides the default for that call.

## Typed output

Free text is hard to use as data. In the output above, each answer is a full sentence, and the
third row got a question back in place of an answer. With `output_type`, every cell is one of the
values you listed. The answer is validated, and the model is asked again if it does not fit.

```python
from typing import Literal

df = flow.map_column(
    df,
    prompt="Classify the sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

Output:

| review | sentiment |
|---|---|
| The food was amazing! | positive |
| Service was slow. | negative |
| I live in Malaysia. | neutral |

`output_type` takes anything Pydantic AI accepts as an output type. `int`, `float` and `bool`
give numeric and boolean columns.

## Several columns from one call

`map_column` adds one column, which you name. `map_columns` takes a pydantic model and adds one
column per field from a single call per row, as in the example at the top.

```python
from pydantic import BaseModel, Field


class Extracted(BaseModel):
    product: str = Field(description="The product being reviewed")
    stars: int = Field(ge=1, le=5)


df = pd.DataFrame({"review": ["The desk lamp is bright and sturdy, five stars."]})
df = flow.map_columns(df, prompt="Extract facts from: {review}", output_type=Extracted)
```

Output:

| review | product | stars |
|---|---|---|
| The desk lamp is bright and sturdy, five stars. | desk lamp | 5 |

Pass `prefix="facts_"` to name the new columns `facts_product`, and so on.

## Chaining with `pipe`

The DataFrame is the first argument, so steps chain with `DataFrame.pipe`. A later prompt can
use a column that an earlier step created, and each step can use its own model.

```python
df = df.pipe(
    flow.map_column, prompt="Summarise in one sentence: {review}", output_column="summary"
).pipe(flow.map_column, prompt="Translate to French: {summary}", output_column="summary_fr")
```

Output:

| review | summary | summary_fr |
|---|---|---|
| The desk lamp is bright and sturdy, five stars. | The reviewer gives the desk lamp five stars, praising it as bright and sturdy. | Le critique attribue à la lampe de bureau cinq étoiles, la louant pour sa luminosité et sa solidité. |

## Filtering rows

`filter` keeps the rows the model says yes to and adds no column.

```python
complaints = flow.filter(df, prompt="Is this customer complaining? {review}")
```

It chains like the other steps, so you can filter cheaply first and spend on the rows that are
left:

```python
replies = df.pipe(flow.filter, prompt="Is this customer complaining? {review}").pipe(
    flow.map_column, prompt="Write a one-line reply to: {review}", output_column="reply"
)
```

## pandas and polars

Pass either kind of DataFrame and you get the same kind back. Everything DFlow does works the same
way for both.

```python
import polars as pl

df = pl.DataFrame({"review": ["The food was amazing!", "Service was slow."]})
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

A polars `LazyFrame` has to be collected first, with `.collect()`. Polars is not installed by
DFlow; it uses the one you already have.

## Guides

The rest of what DFlow does, one page per subject.

| Guide | Covers |
|---|---|
| [Getting a prompt right](https://github.com/szeyu/DFlow/blob/main/docs/prompts.md) | Preview what will be sent, estimate the cost, score a prompt against rows you labelled, compare models, and teach by example. |
| [Images, documents and the web](https://github.com/szeyu/DFlow/blob/main/docs/inputs.md) | Send a picture or a PDF with each row, and let the model search the web or open a link. |
| [Decision models](https://github.com/szeyu/DFlow/blob/main/docs/decision-models.md) | Yes/no, labels, probabilities and rubric scores from models built to decide, such as TypeSafe's Jev. |
| [Long runs and cost](https://github.com/szeyu/DFlow/blob/main/docs/long-runs.md) | Concurrency, progress, retries, resuming after a stop, what a run used, batch pricing, a token budget, and what happens when a row fails. |
| [From the command line](https://github.com/szeyu/DFlow/blob/main/docs/command-line.md) | Run a prompt over a CSV, JSON or Parquet file without writing Python. |

## Notebooks and async code

The plain methods work in Jupyter as they do in a script, and the stop button stops the run:

```python
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

Every method also has an async form with an `a` in front: `amap_column`, `amap_columns`,
`afilter`, `aestimate` and `ascore`. Use those inside your own `async def` code, such as a web
server. The plain form works there too, but it holds up the event loop until it finishes.

```python
df = await flow.amap_column(df, prompt="Summarise: {review}", output_column="summary")
```

## Providers

`model` is a Pydantic AI model string, `provider:model-name`, or a Pydantic AI `Model` object.
DFlow passes it to Pydantic AI unchanged. Model names change often; check the
[Pydantic AI model list](https://pydantic.dev/models/).

| Model string | Key / setting | Extra |
|---|---|---|
| `openai:gpt-6-luna` | `OPENAI_API_KEY` | `openai` |
| `anthropic:claude-haiku-5-5` | `ANTHROPIC_API_KEY` | `anthropic` |
| `google:gemini-3.5-flash-lite` | `GOOGLE_API_KEY` (or `GEMINI_API_KEY`) | `google` |
| `openrouter:openai/gpt-6-luna` | `OPENROUTER_API_KEY` | `openrouter` |
| `ollama:<model>` | `OLLAMA_BASE_URL` (your Ollama server's OpenAI-compatible URL) | `openai` |
| `typesafe:jev-latest` | `TYPESAFE_API_KEY` | `typesafe` |

To pass a key in code instead of the environment, key it by the model-string prefix:
`DFlow(model="anthropic:claude-haiku-5-5", api_keys={"anthropic": "sk-..."})`.

### Using a different server

To send requests to a gateway or a self-hosted server, set `OPENAI_BASE_URL`,
`ANTHROPIC_BASE_URL` or `TYPESAFE_BASE_URL` in the environment. For anything else, including any
server that speaks the OpenAI protocol (vLLM, LM Studio and the like), build the model yourself
and pass it in:

```python
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider

server = OpenAIProvider(base_url="http://localhost:8000/v1", api_key="not-needed")
flow = DFlow(model=OpenAIChatModel("my-model", provider=server))
```

Pydantic AI prints a startup banner in the terminal. Set `PYDANTIC_AI_NO_BANNER=1` to hide it.

## Testing your own code offline

Pass one of Pydantic AI's test models as the model. No key or network is needed:

```python
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel


def respond(messages, info):
    return ModelResponse(parts=[TextPart("stub")])


df = DFlow(model=FunctionModel(respond)).map_column(df, prompt="{review}", output_column="x")
```

`DFlow(model="test")` uses Pydantic AI's `TestModel`, which returns placeholder data.

## Examples

Each script runs as it is. Set `DFLOW_MODEL` to pick the model, or `DFLOW_MODEL=test` to try most
of them without a key.

| Script | Shows |
|---|---|
| [`basic_sentiment.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/basic_sentiment.py) | One new text column |
| [`typed_labels.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/typed_labels.py) | Answers limited to a list of labels |
| [`multi_column.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/multi_column.py) | Several typed columns from one call |
| [`decision_model.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/decision_model.py) | Yes/no, labels, probability and multi-label on Jev |
| [`rubric_scoring.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/rubric_scoring.py) | Scoring on a scale described in words |
| [`two_models.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/two_models.py) | A different model for each column, each with its own token count |
| [`score_a_prompt.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/score_a_prompt.py) | Measuring a prompt against rows you labelled, and seeing what it gets wrong |
| [`checked_answers.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/checked_answers.py) | Your own rules on each answer with pydantic validators; a broken rule asks the model again |
| [`answer_with_reason.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/answer_with_reason.py) | A short reason next to each answer |
| [`filter_then_reply.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/filter_then_reply.py) | Preview a prompt, keep matching rows, then write replies; budget and cost |
| [`polars_frame.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/polars_frame.py) | The same calls on a polars DataFrame |
| [`image_column.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/image_column.py) | Asking about a picture in each row |
| [`pdf_invoices.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/pdf_invoices.py) | Reading a PDF in each row into typed fields |
| [`web_enrichment.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/web_enrichment.py) | Looking facts up on the web and opening a link (needs a real model) |
| [`resume_long_run.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/resume_long_run.py) | Progress, a cache that resumes, and what the run used |
| [`batch_overnight.py`](https://github.com/szeyu/DFlow/blob/main/skills/dflow/examples/batch_overnight.py) | Batch pricing (waits on the provider, so it takes minutes) |

## Coding agent skill

DFlow comes with an agent skill that teaches a coding agent, such as Claude Code, to write
correct DFlow calls. Install it into your project with:

```bash
npx skills add szeyu/DFlow
```

Add `-g` to install it for all your projects. The skill covers installation, model strings,
typed and multi-column output, decision models, chaining, notebooks and error handling. Its
source and runnable examples are in
[`skills/dflow/`](https://github.com/szeyu/DFlow/tree/main/skills/dflow).

## Contributing

See [CONTRIBUTING.md](https://github.com/szeyu/DFlow/blob/main/CONTRIBUTING.md) for the
development setup and how releases are made.

## License

Apache License 2.0. See [LICENSE](https://github.com/szeyu/DFlow/blob/main/LICENSE).
