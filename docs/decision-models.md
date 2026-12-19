# Decision models

Yes/no, labels, probabilities and rubric scores from models built to decide, such as TypeSafe's Jev.

The examples continue from the [README](../README.md): `flow` is a `DFlow` object and `df` is a
DataFrame with a `review` column.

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
