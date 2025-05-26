# llmframemapper/utils/formatter.py

def format_prompt(
        prompt_template: str,
        input_columns: list[str],
        row,
        ) -> str:
    if hasattr(row, 'to_dict'):  # pandas Series
        row_dict = row.to_dict()
    else:  # dict-like object or polars row
        row_dict = dict(row) if not isinstance(row, dict) else row
    
    context = {col: row_dict[col] for col in input_columns}
    return prompt_template.format(**context)
