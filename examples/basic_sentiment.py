# examples/basic_sentiment.py

from llmframemapper import LLMFrameMapper
import pandas as pd
import os
import dotenv
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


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
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).flow(
    input_columns=["sentiment"],
    output_column="language",
    prompt_template="What is the language of this review? Review:{sentiment}. Respond with ONLY one word - either 'English', 'Chinese', or 'Malay'. No additional text, formatting, or punctuation.",
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).extract(
    prompt="Help me to filter out the reviews where rating is greater than 3 and the sentiment is positive.",
    provider="gemini",
    model="models/gemini-2.0-flash-lite"
).visualize()

df2 = mapper.get_dataframe()
print(mapper.get_dataframe())
