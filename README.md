# LLMFrameMapper

*LLM-powered mapping and generation of new columns for your DataFrames.*

---

## Overview

**LLMFrameMapper** is a Python library that enables you to map, enrich, and generate new columns in pandas DataFrames using powerful large language models (LLMs) like GPT. Define prompt templates, provide column context, and quickly augment your tabular data with AI-generated insights, labels, summaries, and more.

---

## Installation (Coming Soon)

    pip install llmframemapper

---

## Quick Example (Coming Soon)

```python
import pandas as pd
from llmframemapper import LLMFrameMapper

df = pd.DataFrame({'review': [
    "The food was amazing!",
    "Service was slow."
]})

mapper = LLMFrameMapper(
    api_keys={
        "openai": "sk-...YOUR-OPENAI-API-KEY...",
        "gemini": "sk-...YOUR-GEMINI-API-KEY..."
        })

# Generate a sentiment column using an LLM
df = mapper.map_column(
    df,
    input_columns=["review"],
    output_column="sentiment",
    system_prompt="You are a helpful assistant.",
    prompt_template="What is the sentiment of this review? {review}, leave the answer in positive, negative or neutral only",
    provider="openai",
    model="gpt-4.1-nano"
)

print(df)
```
---

## Features

- **Flexible LLM mapping:** Use prompt templates for any columns in your DataFrame.
- **Efficient and scalable:** Asynchronous requests to supported LLM providers.
- **Pandas-first:** Built for pandas, with plans to support polars, dask, and more.
- **Pipeline support:** Chain multiple enrichment steps to generate complex features.

---

## License

Licensed under the Apache License, Version 2.0 (see LICENSE).