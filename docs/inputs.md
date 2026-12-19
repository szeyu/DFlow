# Images, documents and the web

Send a picture or a PDF with each row, and let the model search the web or open a link.

The examples continue from the [README](../README.md): `flow` is a `DFlow` object and `df` is a
DataFrame with a `review` column.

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
  providers bill each search. Set a [token budget](long-runs.md#token-budget) for a large frame.
- Answers come from the live web, so check a sample before trusting a whole column.
