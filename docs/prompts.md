# Getting a prompt right

Preview what will be sent, estimate the cost, score a prompt against rows you labelled, compare models, and teach by example.

The examples continue from the [README](../README.md): `flow` is a `DFlow` object and `df` is a
DataFrame with a `review` column.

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

Pass the same arguments as the call you are estimating, `output_column` and `examples`
included. With a `cache`, rows that already have an answer are left out, so the estimate is
what is still to be paid, and the sample's answers are reused by the full run.

## Scoring a prompt

Label a few dozen rows by hand, and `score` tells you how often the model agrees with you.
`expected` names the column that holds your answers.

```python
labelled = pd.DataFrame(
    {
        "ticket": ["I was charged $240 twice.", "This is the worst service ever!!!"],
        "label": ["escalate", "normal"],
    }
)  # ten rows in the real run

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
- `output_type` is one value. To check a pydantic model, score one field at a time.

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
