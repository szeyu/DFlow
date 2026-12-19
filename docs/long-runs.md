# Long runs and cost

Concurrency, progress, retries, resuming after a stop, what a run used, batch pricing, a token budget, and what happens when a row fails.

The examples continue from the [README](../README.md): `flow` is a `DFlow` object and `df` is a
DataFrame with a `review` column.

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
