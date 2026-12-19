---
name: dflow
description: Write correct code with the dflow library, which adds LLM-generated columns to a pandas or polars DataFrame (one model call per row, prompt template over other columns). Use when a task asks to label, classify, extract, summarise, translate or score DataFrame rows with an LLM, or when code imports dflow.
---

# dflow

`DFlow` fills new DataFrame columns with LLM answers, one call per row. It uses Pydantic AI
for every model call, so models are named with Pydantic AI model strings.

## Install

The bare package has no provider SDK. Pick the extra for the model string prefix:

| Model prefix | Install |
|---|---|
| `openai:` | `pip install "dflow-llm[openai]"` |
| `anthropic:` | `pip install "dflow-llm[anthropic]"` |
| `google:` | `pip install "dflow-llm[google]"` |
| `openrouter:` | `pip install "dflow-llm[openrouter]"` |
| `ollama:` | `pip install "dflow-llm[openai]"` (Ollama is reached through the OpenAI SDK) |
| `typesafe:` | `pip install "dflow-llm[typesafe]"` |

With uv: `uv add "dflow-llm[openai]"`. A missing SDK raises `ImportError` naming the extra.

Keys come from the provider's environment variable: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`,
`GOOGLE_API_KEY` (or `GEMINI_API_KEY`), `OPENROUTER_API_KEY`, `TYPESAFE_API_KEY`. Ollama needs
`OLLAMA_BASE_URL`. To pass a key in code: `DFlow(model=..., api_keys={"openai": "sk-..."})`,
keyed by the model-string prefix.

To use another server (a gateway, a self-hosted model), set `OPENAI_BASE_URL`,
`ANTHROPIC_BASE_URL` or `TYPESAFE_BASE_URL`, or pass a Pydantic AI model object:
`DFlow(model=OpenAIChatModel("my-model", provider=OpenAIProvider(base_url="http://localhost:8000/v1", api_key="x")))`.

## The call

```python
import pandas as pd
from dflow import DFlow

df = pd.DataFrame({"review": ["The food was amazing!", "Service was slow."]})
flow = DFlow(model="openai:gpt-6-luna", concurrency=8)

out = flow.map_column(
    df,
    prompt="Summarise this review in five words: {review}",
    output_column="summary",
)
```

- `{placeholders}` in `prompt` are column names. There is no `input_columns` argument.
- Braces that do not hold a column name are literal text, so JSON in a prompt needs no escaping:
  `prompt='Reply as {"label": "..."} for: {review}'`. To write a literal `{review}`, double the
  braces: `{{review}}`.
- `{name:spec}` applies a format spec, e.g. `{price:.2f}` or `{amount:,}`.
- `{name:document}` does the same for a PDF (path, URL or bytes).
- `{name:image}` sends that row's image at that point in the prompt. The cell can be a file
  path, an `https://` URL or bytes. The model must accept images (decision models do not). A
  missing file raises before any model call.
- A placeholder that is not a column raises `ValueError` before any model call.
- `df` is the only positional argument; everything else is keyword-only.
- It returns a new DataFrame. The input is not modified; index and row order are kept.
- `df` can be a pandas or a polars DataFrame; the result is the same kind. A polars
  `LazyFrame` must be collected first with `.collect()`.
  Always assign the result: `df = flow.map_column(df, ...)`.
- `system_prompt="..."` sets the instructions for every row.
- `model=` on a call overrides the instance default for that call; so does `concurrency=`.
- An empty cell is put into the prompt as empty text.

## Typed output

Pass `output_type` to constrain or type the answer. Pydantic AI validates it and asks the model
again if the answer does not fit.

```python
from typing import Literal

out = flow.map_column(
    df,
    prompt="Sentiment of this review: {review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

`int`, `float`, `bool` and pydantic models also work as `output_type` in `map_column`.

## Several columns from one call

Use `map_columns` with a pydantic model; each field becomes a column (name = field name, plus
optional `prefix=`).

```python
from pydantic import BaseModel, Field


class ReviewFacts(BaseModel):
    product: str
    stars: int = Field(ge=1, le=5)


out = flow.map_columns(df, prompt="Extract facts from: {review}", output_type=ReviewFacts)
```

## Chaining

```python
out = df.pipe(flow.map_column, prompt="Summarise: {review}", output_column="summary").pipe(
    flow.map_column, prompt="Translate to French: {summary}", output_column="summary_fr"
)
```

A later step can use any column an earlier step created.

## Notebooks and async code

The sync methods work in scripts and in Jupyter. Inside an `async def` (a web server, an agent
loop) use the async variants so the event loop is not blocked while the rows run:

```python
out = await flow.amap_column(df, prompt="Summarise: {review}", output_column="summary")
out = await flow.amap_columns(df, prompt="Extract: {review}", output_type=ReviewFacts)
```

## Errors

- `on_error="raise"` (default): the first failing row's exception propagates, with a note
  giving the row position; remaining calls are cancelled and no DataFrame is returned.
- `on_error="null"`: failed rows are left empty (missing value) and a `RuntimeWarning` reports
  how many rows failed. Use this for large runs where a few failures are acceptable.
- A setup mistake is raised with either setting, because it would fail every row: an output type
  the model does not support, a rejected API key, an unknown model name.
- `progress=True` (on `DFlow(...)` or per call) shows rows finished while a call runs: a tqdm
  bar if tqdm is installed, plain lines on stderr otherwise.
- `flow.last_run` is the row and token count of the most recent call and `flow.usage` is the
  total for that `DFlow` object. Both are a `Usage` with `rows`, `from_cache`, `failed`,
  `input_tokens`, `output_tokens`, and `cost` (estimated US dollars, or None when the price is
  unknown); `print(flow.last_run)` gives a one-line summary.
- `flow.score(df, prompt=..., expected="label", output_type=...)` runs the prompt on rows that
  already have the right answer in the `expected` column and returns a `Score`: `matched`, `rows`,
  `accuracy`, and `misses` (a frame of the wrong rows with the model's `answer`). Use it to compare
  prompts or models. For labels, yes/no and numbers, not free text.
- `flow.compare(df, prompt=..., expected="label", models=[...])` scores the same rows on each
  model and prints a table of matches and cost; `.results` has each model's `Score` and `Usage`.
- `examples=labelled_df` on `map_column`, `map_columns` and `score` shows the model worked
  examples: the prompt's columns plus the answer column (`output_column`, the field columns, or
  `expected`). A handful is enough; they are sent with every row, including any images or documents
  they carry.
- `flow.estimate(df, prompt=...)` runs 5 sample rows and returns an `Estimate` of the tokens and
  cost for the whole frame (`--estimate` on the command line).
- `flow.preview(df, prompt=..., n=3)` returns the prompts the first rows would send, with no
  model call. Use it to check a template before a run (`--preview` on the command line).
- `flow.filter(df, prompt="Is this a complaint? {review}")` returns only the rows the model
  says yes to, with no new column (`afilter` in async code).
- There is also a `dflow` command for one column on a file, no Python needed:
  `dflow run in.csv --prompt "...{col}..." --out out.csv --model provider:name`, with `--labels`,
  `--type`, `--cache`, `--token-budget`, `--web-search`, `--skip-failed`.
- `web_search=True` on a call lets the model search the web per row, and `web_fetch=True` lets
  it open pages such as a link in a column. Search works on Claude, GPT and Gemini; fetch on
  Claude and Gemini only. Neither works on decision models or the `test` model. A number
  (`web_search=3`) caps searches per row on Claude only. Both use many more tokens.
- Rows with an identical filled-in prompt are sent once per call and share the answer. Use
  `DFlow(..., ask_repeats=True)` when each row needs its own answer to the same prompt.
- `DFlow(..., batch=True)` sends rows through the provider's batch API: about half the price,
  but the call waits minutes to hours for answers. Only for work that can wait.
- `token_budget=N` on `DFlow(...)` stops sending rows once that object has used N tokens.
  Unsent rows fail with `dflow.TokenBudgetExceeded` and follow `on_error`.
- For long runs pass `cache="answers.jsonl"` to `DFlow(...)`. Answers are saved as they arrive
  and a rerun only asks the rows that are missing. A stored answer is reused only for the same
  model, system prompt, output type and filled-in prompt. Failed rows are not stored.
- Rate-limit, overload, server and connection errors are retried with backoff, up to
  `max_retries` times (default 3; set on `DFlow(...)` or per call; 0 turns it off). A row that
  still fails is then handled by `on_error`.

## Decision models (TypeSafe Jev)

`typesafe:jev-latest` is a decision model: it answers typed questions about a text and writes no
text. Use it for label, yes/no, probability and multi-label columns; use a general model for
summaries, translations or any free text.

| `output_type` | Answer |
|---|---|
| `Literal[...]` or `Enum` of 2+ options (255 at most) | one option |
| `bool` | yes or no |
| `float` with `ge=0, le=1` | probability of yes |
| `list[Literal[...]]` | every option that applies |
| pydantic model of the above | one column per field |
| `str`, `int`, a model with a text field | not supported, raised before sending |

Rules for writing the call:

- `prompt` holds only the text to judge, usually just `{column}`.
- The question goes in `system_prompt`, or in `Field(description=...)` of each field for
  `map_columns`. The model's docstring states the overall goal.
- A `bool` column must have its question in `system_prompt`. With the question only in `prompt`
  the call raises "asks the model nothing".
- A `Literal` column works with or without a question, because its options say what is asked.

One label column:

```python
jev = DFlow(model="typesafe:jev-latest")

out = jev.map_column(
    df,
    prompt="{review}",
    output_column="sentiment",
    output_type=Literal["positive", "negative", "neutral"],
)
```

One yes/no column:

```python
out = jev.map_column(
    df,
    prompt="{review}",
    output_column="complaint",
    output_type=bool,
    system_prompt="Is the customer complaining?",
)
```

Several columns from one call, including a probability and a multi-label list:

```python
Topic = Literal["food", "delivery", "support", "furniture"]


class Judged(BaseModel):
    """Judge a customer review."""

    complaint: bool = Field(description="Is the customer complaining?")
    sentiment: Literal["positive", "negative", "neutral"] = Field(description="Overall sentiment")
    anger: float = Field(ge=0, le=1, description="Is the customer angry?")
    topics: list[Topic] = Field(description="Which topics does the review mention?")


out = jev.map_columns(df, prompt="{review}", output_type=Judged)
```

A decision model for labels, then a general model for text, in one chain:

```python
out = df.pipe(jev.map_columns, prompt="{review}", output_type=Judged).pipe(
    flow.map_column,
    prompt="Write a one-sentence reply to this {sentiment} review: {review}",
    output_column="reply",
)
```

## Offline tests

Use Pydantic AI's test models as `model`; no network or key needed:

```python
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel


def respond(messages, info):
    return ModelResponse(parts=[TextPart("stub answer")])


out = DFlow(model=FunctionModel(respond)).map_column(df, prompt="{review}", output_column="x")
```

`DFlow(model="test")` uses `TestModel`, which returns placeholder text or schema-valid data.

## Common mistakes

- Forgetting to assign the result (`flow.map_column(df, ...)` alone does nothing to `df`).
- Using `input_columns=` or `prompt_template=`: these do not exist; use `prompt=`.
- A model string without a provider prefix (`"gpt-6-luna"`): always `provider:model`.
- Installing bare `dflow` and expecting `openai:` models to work: install the extra.
- Doubling the braces around JSON in a prompt: not needed, though it still works.
- Calling sync methods inside `async def` code: it works but blocks the event loop; use
  `await flow.amap_column(...)` there.
- `map_columns` with a non-pydantic `output_type`: raises `TypeError`; use `map_column`.
- Asking a `typesafe:` model for free text (the default `str`, or a model with a `str` field):
  it raises before sending. See "Decision models".
- Putting a yes/no question in `prompt` for a `typesafe:` model: put it in `system_prompt`.

## Examples

Runnable scripts in `examples/`:

| Script | Shows |
|---|---|
| `basic_sentiment.py` | One new text column |
| `typed_labels.py` | Answers limited to a list of labels |
| `multi_column.py` | Several typed columns from one call |
| `decision_model.py` | Yes/no, labels, probability and multi-label on Jev |
| `rubric_scoring.py` | Scoring on a scale described in words |
| `two_models.py` | A different model for each column, each with its own token count |
| `score_a_prompt.py` | Measuring a prompt against rows you labelled, and seeing what it gets wrong |
| `checked_answers.py` | Your own rules on each answer with pydantic validators; a broken rule asks the model again |
| `answer_with_reason.py` | A short reason next to each answer |
| `filter_then_reply.py` | Preview a prompt, keep matching rows, then write replies; budget and cost |
| `polars_frame.py` | The same calls on a polars DataFrame |
| `image_column.py` | Asking about a picture in each row |
| `pdf_invoices.py` | Reading a PDF in each row into typed fields |
| `web_enrichment.py` | Looking facts up on the web and opening a link (needs a real model) |
| `resume_long_run.py` | Progress, a cache that resumes, and what the run used |
| `batch_overnight.py` | Batch pricing (waits on the provider, so it takes minutes) |

Set `DFLOW_MODEL=test` to run them offline.
