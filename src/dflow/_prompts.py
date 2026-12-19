"""Turn a prompt template and a DataFrame into one rendered prompt per row.

Braces in a template follow three rules:

- `{name}` or `{name:spec}` where `name` is a column is replaced by that row's value.
- `{word}` that looks like a column name but is not one is an error, so a typo is caught before
  any model call.
- Anything else in braces is literal text, so JSON can be written as it is. Doubling the braces
  (`{{...}}`) also means literal braces, as in `str.format`.
"""

import difflib
from dataclasses import dataclass

import pandas as pd

from dflow._runner import RowJob

# A brace group holding any of these is prose or JSON, never a column reference.
_LITERAL_CHARS = frozenset("\"'{},\n")


@dataclass(frozen=True)
class _Field:
    column: str
    spec: str


_Part = str | _Field


def build_jobs(df: pd.DataFrame, template: str) -> list[RowJob]:
    """One job per row, or ValueError if the template names a column that does not exist."""
    by_name = {str(c): c for c in df.columns}
    parts = _parse(template, frozenset(by_name))
    used = dict.fromkeys(part.column for part in parts if isinstance(part, _Field))
    values = {name: df[by_name[name]].tolist() for name in used}
    return [
        RowJob(index=i, prompt="".join(_render(part, values, i) for part in parts))
        for i in range(len(df))
    ]


def _render(part: _Part, values: dict[str, list[object]], row: int) -> str:
    if isinstance(part, str):
        return part
    value = values[part.column][row]
    if _is_missing(value):
        # An empty cell goes into the prompt as empty text, not as the word 'nan' or 'None'.
        return ""
    return format(value, part.spec)


def _is_missing(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    return isinstance(value, float) and value != value


def _parse(text: str, known: frozenset[str]) -> list[_Part]:
    parts: list[_Part] = []
    i = 0
    while i < len(text):
        end = _matching_brace(text, i) if text[i] == "{" else None
        if end is None:
            parts.append(text[i])
            i += 1
            continue
        inner = text[i + 1 : end]
        field = _as_field(inner, known)
        if field is not None:
            parts.append(field)
        else:
            # `{{...}}` escapes one level of braces; either way the content may hold placeholders.
            body = inner[1:-1] if _is_one_group(inner) else inner
            parts.extend(["{", *_parse(body, known), "}"])
        i = end + 1
    return _merge_text(parts)


def _as_field(inner: str, known: frozenset[str]) -> _Field | None:
    """The column a brace group refers to, None if it is literal text, ValueError if a typo."""
    if inner in known:
        return _Field(inner, "")
    if not inner.strip() or _LITERAL_CHARS & set(inner):
        return None
    name, colon, spec = inner.partition(":")
    if colon and (not spec or " " in spec):
        return None
    if name in known:
        return _Field(name, spec)
    close = difflib.get_close_matches(name.strip(), sorted(known), n=1)
    hint = f" Did you mean {{{close[0]}}}?" if close else ""
    raise ValueError(
        f"Prompt placeholder {{{inner}}} does not match any column.{hint} "
        f"Available columns: {sorted(known)}. "
        f"To keep it as literal text, double the braces: {{{{{inner}}}}}."
    )


def _matching_brace(text: str, start: int) -> int | None:
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _is_one_group(inner: str) -> bool:
    return inner.startswith("{") and _matching_brace(inner, 0) == len(inner) - 1


def _merge_text(parts: list[_Part]) -> list[_Part]:
    merged: list[_Part] = []
    for part in parts:
        if isinstance(part, str) and merged and isinstance(merged[-1], str):
            merged[-1] += part
        else:
            merged.append(part)
    return merged
