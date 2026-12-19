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

A few things to know:

- `{review}` refers to the `review` column. You can use any column, and several in one prompt.
- A misspelled placeholder such as `{reveiw}` raises `ValueError` before any model call and
  suggests the column you meant.
- Other text in braces is left as written, so a JSON example in a prompt needs no escaping:
  `prompt='Reply as {"label": "..."} for: {review}'`. To write a literal `{review}`, double the
  braces: `{{review}}`.
- Braces inside your data are never interpreted.
- `map_column` returns a new DataFrame and leaves the input unchanged. Index and row order are
  kept.
- If `output_column` names a column that already exists, the result has the new values in it,
  as with any DataFrame assignment.
- An empty cell goes into the prompt as empty text.
- `system_prompt="..."` sets instructions for every row, and `model=` on a call overrides the
  default for that call.

## Checking a prompt first

`preview` shows what the first rows would send, without calling a model, so a wrong prompt
costs nothing.

```python
for prompt in flow.preview(df, prompt="Summarise in five words: {review}"):
    print(prompt)
```

```text
Summarise in five words: The food was amazing!
Summarise in five words: Service was slow.
```

It shows three rows unless you pass `n=`. On the command line, add `--preview` to a
`dflow run` command.

## Estimating a run

`estimate` runs five rows for real and scales the result up, so you know roughly what the whole
frame will use before you commit to it.

```python
print(flow.estimate(df, prompt="Sentiment of: {review}"))
```

```text
40 rows: about 9,424 input tokens, 448 output tokens, about $0.0012 (from 5 sample rows)
```

The real run of those 40 rows used 9,551 input tokens. The sample rows are spread over the
frame, repeated rows are counted once, and the five calls are paid for. If your rows vary a lot
in length, pass a bigger `sample=`. On the command line, add `--estimate`.

## Scoring a prompt

Label a few dozen rows by hand, and `score` tells you how often the model agrees with you.
`expected` names the column that holds your answers.

```python
score = flow.score(
    labelled,
    prompt="Should this support ticket be escalated? {ticket}",
    expected="label",
    output_type=Literal["escalate", "normal"],
)
print(score)
print(score.misses)
```

```text
8 of 10 match (80%)
                                                       ticket  label   answer
              This is the worst service ever, I am furious!!! normal escalate
Your site has been down all morning and I am losing patience. normal escalate
```

The misses show what to fix: here the model escalates on an angry tone. After the prompt said
when to escalate, the same ten rows scored 10 of 10. Score again after changing a prompt or a
model, and the change is measured.

- `score.accuracy` is the share that matched, and `score.misses` is a DataFrame of the rows the
  model got wrong.
- Rows with an empty expected answer are left out and not sent.
- Text is compared without minding case or outer spaces. It suits labels, yes/no and numbers.
  Free text will rarely match word for word.
- Keep the expected column out of the prompt.

## Comparing models

`compare` scores the same labelled rows on several models, so you can pick the cheapest one
that is good enough.

```python
print(
    flow.compare(
        labelled,
        prompt="Should this support ticket be escalated? {ticket}",
        expected="label",
        output_type=Literal["escalate", "normal"],
        models=[
            "anthropic:claude-haiku-5-5",
            "anthropic:claude-sonnet-5-5",
            "openai:gpt-6-luna",
            "typesafe:jev-latest",
        ],
    )
)
```

```text
model                        match          cost
anthropic:claude-haiku-5-5   8 of 10 (80%)  $0.00029
anthropic:claude-sonnet-5-5  7 of 10 (70%)  $0.0087
openai:gpt-6-luna            6 of 10 (60%)  $0.00035
typesafe:jev-latest          9 of 10 (90%)  $0.00013
```

That is a real run on ten rows, which is too few to rank models by: one row is ten points.
Use a few dozen labelled rows before deciding. Every model in the list is paid for, and
`comparison.results` holds each model's `Score` and `Usage`.

## Teaching by example

When rewording the prompt is not enough, show the model a few rows you answered yourself.
`examples` is a DataFrame with the prompt's columns plus the answer column.

```python
examples = pd.DataFrame(
    {
        "ticket": [
            "Absolutely disgusting support, I am so angry.",
            "The $450 refund never arrived.",
        ],
        "action": ["normal", "escalate"],
    }
)

df = flow.map_column(
    df,
    prompt="Should this support ticket be escalated? {ticket}",
    output_column="action",
    output_type=Literal["escalate", "normal"],
    examples=examples,
)
```

On the ten tickets from the section above, that prompt with no rule in it scored 8 of 10 on
Claude Haiku and 7 of 10 on GPT. With five examples and the same prompt, both scored 10 of 10.

- The answer is read from the column named by `output_column`. `map_columns` wants one column
  per field, and `score` reads the `expected` column.
- Every example is sent with every row, so a handful is the usual number. More examples cost
  more input tokens on each call.
- Examples can carry images and documents too: use the same `{photo:image}` prompt. Those
  files are then sent again with every row, so keep such examples few.
- When scoring, keep the examples and the scored rows separate, or the score flatters the prompt.

## pandas and polars

Pass either kind of DataFrame and you get the same kind back. Everything on this page works the
same way for both.

```python
import polars as pl

df = pl.DataFrame({"review": ["The food was amazing!", "Service was slow."]})
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

A polars `LazyFrame` has to be collected first, with `.collect()`. Polars is not installed by
DFlow; it uses the one you already have.

## Images

Write `{column:image}` where a picture should go in the prompt. A cell can hold a file path, a
web address or the image's bytes.

```python
products = pd.DataFrame(
    {
        "item": ["mug", "plate"],
        "photo": ["photos/mug.png", "https://example.com/plate.jpg"],
    }
)

products = flow.map_column(
    products,
    prompt="This is the {item}: {photo:image} What colour is it?",
    output_column="colour",
    output_type=Literal["red", "green", "blue", "yellow"],
)
```

```text
    item colour
0    mug    red
1  plate   blue
```

- The model has to be one that accepts images. Decision models such as Jev only judge text and
  say so.
- A missing file is reported with its row number before any model call.
- A row with an empty cell is sent as text alone.
- Files are read one row at a time, so a large frame of photos is never all in memory.

## PDFs and other documents

`{column:document}` works like `{column:image}`, for PDFs. The cell can be a file path, a web
address or the file's bytes.

```python
class Invoice(BaseModel):
    number: int
    customer: str
    total: float


invoices = pd.DataFrame({"file": ["invoices/1042.pdf", "invoices/1043.pdf"]})
invoices = flow.map_columns(
    invoices, prompt="Read this invoice: {file:document}", output_type=Invoice
)
```

```text
   number           customer  total
0    1042  Northwind Traders  318.5
1    1043   Blue Harbor Cafe   72.0
```

The model has to accept documents. A prompt can hold images and documents together.

## Looking things up on the web

`web_search=True` lets the model search the web for each row, so it can fill in facts your
DataFrame does not have.

```python
class Company(BaseModel):
    website: str = Field(description="The official website, as a bare domain like example.com")
    founded: int = Field(description="The year it was founded")
    kind: Literal["software", "hardware", "food", "retail", "other"]


companies = pd.DataFrame({"company": ["Pydantic", "Raspberry Pi"]})
companies = flow.map_columns(
    companies, prompt="Look up this company: {company}", output_type=Company, web_search=True
)
```

```text
        company          website  founded      kind
0      Pydantic     pydantic.dev     2022  software
1  Raspberry Pi  raspberrypi.com     2009  hardware
```

`web_fetch=True` lets it open pages, which is how a link in a column gets read:

```python
pages = pd.DataFrame({"link": ["https://www.python.org/about/"]})
pages = flow.map_column(
    pages,
    prompt="Open {link} and say in one sentence what the page is about.",
    output_column="about",
    web_fetch=True,
)
```

- Both use the provider's own tools, so it depends on the model. Search works on Claude, GPT
  and Gemini models. Opening pages works on Claude and Gemini; OpenAI has no such tool.
  Decision models such as Jev have neither. A model that lacks one says so before any row is
  sent.
- `web_search=3` caps the searches per row. Claude models support a cap; OpenAI and Gemini
  models reject it, so use `True` with them.
- It costs more than a plain call. The three rows above used about 51,000 input tokens, and
  providers bill each search. Set a [token budget](#token-budget) for a large frame.
- Answers come from the live web, so check a sample before trusting a whole column.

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

## Decision models

TypeSafe's Jev is a decision model. It answers typed questions about a text and writes no text
of its own, which suits label, yes/no and score columns. For summaries or anything else that
needs free text, use a general model. Both kinds can be steps in the same chain.

| `output_type` | Jev answers with |
|---|---|
| `Literal[...]` or an `Enum` of two or more options | One of the options |
| `bool` | Yes or no |
| `float` bounded with `ge=0, le=1` | The probability of yes |
| `list[Literal[...]]` | Every option that applies |
| `Rubric({...})` from Pydantic AI | The level on a described scale, see below |
| A pydantic model of the above | One column per field |
| `str`, `int`, or a model with a text field | Not supported; raised before anything is sent |

Put the text to judge in `prompt` and the question in `system_prompt`, or in each field's
description when you use `map_columns`:

```python
reviews = pd.DataFrame(
    {"review": ["The food was amazing!", "Service was slow.", "I live in Malaysia."]}
)

jev = DFlow(model="typesafe:jev-latest")
df = jev.map_column(
    reviews,
    prompt="{review}",
    output_column="complaint",
    output_type=bool,
    system_prompt="Is the customer complaining?",
)
```

Output:

| review | complaint |
|---|---|
| The food was amazing! | False |
| Service was slow. | True |
| I live in Malaysia. | False |

A `bool` column needs its question in `system_prompt`. With the question only in `prompt`, Jev
has nothing to answer and the call raises. A `Literal` column works either way, because its
options say what is being asked.

A rubric is a scale where you describe each level in words and get the level number back. It
works on general models too.

```python
from pydantic_ai import Rubric

Urgency = Rubric(
    {
        1: "It can wait a few days.",
        2: "It should be handled today.",
        3: "Money is at risk until someone acts.",
    },
    description="How urgent the ticket is.",
)

tickets = pd.DataFrame(
    {
        "ticket": [
            "Could you update the logo on the invoice template when you get a chance?",
            "Our payment run fails in an hour and finance is waiting on a fix.",
        ]
    }
)
tickets = flow.map_column(tickets, prompt="{ticket}", output_column="urgency", output_type=Urgency)
```

```text
                                              ticket  urgency
0  Could you update the logo on the invoice templ...        1
1  Our payment run fails in an hour and finance i...        3
```

## Concurrency

At most `concurrency` calls are in flight at once. The default is 8. Set it for every call on
the object, or for one call:

```python
flow = DFlow(model="openai:gpt-6-luna", concurrency=4)
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary", concurrency=2)
```

The cap is on simultaneous calls. It does not limit calls per minute.

## Progress

Turn on `progress` to watch a long run. It can be set for every call or for one.

```python
flow = DFlow(model="openai:gpt-6-luna", progress=True)
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

```text
DFlow: 100%|██████████| 20/20 [00:03<00:00,  6.59row/s]
```

The bar comes from [tqdm](https://github.com/tqdm/tqdm) when you have it installed, and it
works in notebooks too. Without tqdm you get a plain line about every tenth of the way, such
as `DFlow: 10/20 rows`.

## Repeated rows

Rows whose filled-in prompt is exactly the same are sent once per call and share the answer, so
a column with many repeated values costs only as many calls as it has different values. The
report shows how many rows were saved this way. Here ten rows held three different products:

```text
10 rows (7 repeated): 682 input tokens, 34 output tokens
```

If every row should get its own answer to the same prompt, for example "invent a product
name", pass `DFlow(..., ask_repeats=True)`.

## Rate limits and retries

When a provider answers with a rate-limit, overload, server or connection error, DFlow waits and
tries that row again, up to `max_retries` times (default 3). It waits for as long as the provider
asks, or backs off exponentially when the provider gives no time. A row keeps its concurrency
slot while it waits, so a rate-limited run slows down by itself.

```python
flow = DFlow(model="openai:gpt-6-luna", max_retries=5)
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary", max_retries=0)
```

`max_retries=0` turns retrying off. A row that still fails after the last retry is handled by
`on_error`. An exhausted quota is not retried, because waiting does not fix it.

## Resuming a long run

Give DFlow a file to keep answers in. Each answer is written to it as soon as it arrives, so if
a run stops halfway (an error, a closed laptop, Ctrl-C) you run the same code again and only
the missing rows are sent to the model.

```python
flow = DFlow(model="openai:gpt-6-luna", cache="answers.jsonl")
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

A stored answer is reused only when the model, the system prompt, the output type and the
filled-in prompt are all the same. Change any of them and that row is asked again. Rows that
failed are never stored. A stored answer that no longer fits the output type is asked again. To
start fresh, delete the file.

The file holds the model's answers as plain text, so keep it out of version control if your
data is private.

## What a run used

After a call, `last_run` says how many rows were processed and how many tokens the provider
counted. `usage` is the same thing added up over every call made with that `DFlow` object.

```python
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")

print(flow.last_run)
print(flow.usage.input_tokens)
```

```text
2 rows: 419 input tokens, 16 output tokens
419
```

On a bigger run with a cache it reads like
`1,200 rows (200 from cache, 3 failed): 340,000 input tokens, 28,000 output tokens`. Rows
answered from the cache and rows that failed add no tokens. If a call raises, `last_run` covers
the rows that finished before the error. When Pydantic AI knows the model's price, the report ends with an estimate in US dollars, such
as `about $0.42`, and `flow.usage.cost` holds the figure. It is an estimate from a price table,
so your provider's bill is the real number.

## Batch pricing

Providers charge less, typically half, for requests sent through their batch API, in exchange
for answering later. `batch=True` sends each call's rows that way.

```python
flow = DFlow(model="anthropic:claude-haiku-5-5", batch=True, cache="answers.jsonl")
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary")
```

- The call waits until the answers are back. That is often minutes, and a provider may take up
  to a day, so use it for work that does not need an answer now.
- Keep the program running while it waits. If it stops, the batch is lost. With a `cache`, the
  answers that did arrive are kept.
- The model has to have a batch API.
- `concurrency` does not apply, since all rows are sent together, and `token_budget` is checked
  before a batch is sent, not during it.

## Token budget

Set `token_budget` to cap what a `DFlow` object may spend, input and output tokens together,
over all its calls. It is a safety net for a large frame or a prompt that turns out longer than
you thought.

```python
flow = DFlow(model="openai:gpt-6-luna", token_budget=2_000_000, cache="answers.jsonl")
df = flow.map_column(df, prompt="Summarise: {review}", output_column="summary", on_error="null")
```

Once the budget is used, the remaining rows are not sent. They fail with `TokenBudgetExceeded`
and follow `on_error` like any failed row: the default raises, `"null"` leaves them empty.
With a `cache` the answered rows are kept, so you can raise the budget and run again for the
rest. Calls already in flight when the budget is reached still finish, so the total can end a
little above it.

## When a row fails

- `on_error="raise"` (default): the first failure is raised with a note giving the row position.
  No further rows are sent. Rows already with the model are left to finish first, since they
  are paid for, so with a `cache` their answers are kept.
- `on_error="null"`: failed rows are left empty and a `RuntimeWarning` says how many failed.

```python
df = flow.map_column(df, prompt="{review}", output_column="summary", on_error="null")
```

A cell that cannot be used, such as a missing image file, counts as a failed row too. With
`"raise"` it is reported before any model call is paid for.

A setup mistake is raised with either setting, because it would fail every row the same way.
That covers an output type the model does not support, a rejected API key and an unknown model
name.

## From the command line

Installing DFlow also gives you a `dflow` command, for when you have a file and don't want to
write Python.

```bash
export ANTHROPIC_API_KEY=sk-...
dflow run reviews.csv \
  --prompt "Sentiment of this review: {review}" \
  --labels "positive,negative,neutral" \
  --column sentiment \
  --out labelled.csv \
  --model anthropic:claude-haiku-5-5
```

```text
DFlow: 100%|██████████| 3/3 [00:01<00:00,  2.35row/s]
dflow: wrote labelled.csv (3 rows: 701 input tokens, 34 output tokens)
```

```text
review,stars,sentiment
The food was amazing!,5,positive
Service was slow and the soup was cold.,2,negative
I live in Malaysia.,3,neutral
```

- Files can be `.csv`, `.tsv`, `.jsonl`, `.json` or `.parquet`, for reading and for writing.
- `--labels` picks from a list. `--type int`, `float` or `bool` gives a number or a yes/no.
  With neither you get text.
- `--cache answers.jsonl` keeps answers so a rerun resumes, `--token-budget` caps spending,
  `--web-search` and `--web-fetch` let the model use the web, and `--skip-failed` leaves a
  failed row empty where the default stops at the first failure.
- Set `DFLOW_MODEL` once to leave out `--model`. Run `dflow run --help` for the full list.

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
