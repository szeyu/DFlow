# llmframemapper/utils/formatter.py

import pandas as pd

def format_prompt(
        prompt_template: str,
        input_columns: list[str],
        row: pd.Series,
        ) -> str:
    context = {col: f"{col}: {row[col]}" for col in input_columns}
    return prompt_template.format(**context)
