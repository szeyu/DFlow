# examples/basic_sentiment.py

import json
import pandas as pd
import os
import dotenv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llmframemapper import DataFrameFlow

dotenv.load_dotenv()

df = pd.DataFrame({
    "review": [
        "The food was amazing!",
        "Service was slow.",
        "I live in Malaysia",
        "The atmpshere was great, but the food was just okay.",
        "The food was delicious, would definitely come back again!",
        "The food was blant, the attitude of the staff was terrible.",
    ],
    "rating": [5, 2, 4, 3, 5, 1],
})

mapper = DataFrameFlow(df, api_keys={
    "openai": os.getenv("OPENAI_API_KEY"),
    "gemini": os.getenv("GEMINI_API_KEY"),
    "deepseek_tc": os.getenv("DEEPSEEK_TENCENT_API_KEY")
})

df = mapper.flow(
    input_columns=["review"],
    output_column="sentiment",
    prompt_template="What is the sentiment of this review? Review:{review}, leave the answer in positive, negative or neutral only",
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).flow(
    input_columns=["sentiment"],
    output_column="language",
    prompt_template="What is the language of this review? Review:{sentiment}. Respond with ONLY one word - either 'English', 'Chinese', or 'Malay'. No additional text, formatting, or punctuation.",
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).extract(
    prompt="Help me to filter the data from the review dataframe where the rating is greater then 3 and the sentiment is positive.",
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).visualize()

df2 = mapper.get_dataframe()
print(mapper.get_dataframe())
# output_path = 'results.json'
# df2.to_json(output_path, orient='records', indent=4)
# print(f"DataFrame saved to {output_path}")