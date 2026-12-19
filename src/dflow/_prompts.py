from string import Formatter

import pandas as pd

from dflow._runner import RowJob


def placeholders(template: str, columns: pd.Index) -> list[str]:
    """Return the column names a template references, or raise ValueError before any model call."""
    known = {str(c) for c in columns}
    names: list[str] = []
    for _literal, field, spec, _conversion in Formatter().parse(template):
        if field is None:
            continue
        if field == "" or field.isdigit():
            raise ValueError(
                f"Prompt placeholder {{{field}}} is positional; name a column, e.g. {{review}}."
            )
        if "." in field or "[" in field:
            raise ValueError(
                f"Prompt placeholder {{{field}}} uses attribute or index access, which is not "
                "supported; reference a column by its exact name."
            )
        if spec and "{" in spec:
            raise ValueError(f"Prompt placeholder {{{field}}} nests a field in its format spec.")
        if field not in known:
            raise ValueError(
                f"Prompt placeholder {{{field}}} does not match any column. "
                f"Available columns: {sorted(known)}. Write a literal brace as {{{{ or }}}}."
            )
        if field not in names:
            names.append(field)
    return names


def build_jobs(df: pd.DataFrame, template: str, names: list[str]) -> list[RowJob]:
    by_name = {str(c): c for c in df.columns}
    columns = {n: [_blank_if_missing(v) for v in df[by_name[n]].tolist()] for n in names}
    return [
        RowJob(index=i, prompt=template.format_map({n: columns[n][i] for n in names}))
        for i in range(len(df))
    ]


def _blank_if_missing(value: object) -> object:
    """An empty cell goes into the prompt as empty text, not as the word 'nan' or 'None'."""
    missing = value is None or value is pd.NA or value is pd.NaT
    return "" if missing or (isinstance(value, float) and value != value) else value
