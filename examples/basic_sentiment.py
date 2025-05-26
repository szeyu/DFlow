# examples/basic_sentiment.py

import pandas as pd
import os
import dotenv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llmframemapper import LLMFrameMapper

dotenv.load_dotenv()

df = pd.DataFrame({
    "review": [
        "The food was amazing!",
        "Service was slow.",
        "I live in Malaysia"
    ]
})

mapper = LLMFrameMapper(api_keys={
    "openai": os.getenv("OPENAI_API_KEY"),
    "gemini": os.getenv("GEMINI_API_KEY"),
    "deepseek_tc": os.getenv("DEEPSEEK_TENCENT_API_KEY")
})

# Generate a sentiment column using an LLM
df = mapper.map_column(
    df,
    input_columns=["review"],
    output_column="sentiment",
    prompt_template="What is the sentiment of this review? Review:{review}, leave the answer in positive, negative or neutral only",
    
    provider="openai",
    model="gpt-4.1-nano"

    # provider="deepseek_tc",
    # model="deepseek-v3"
)

print(df)