"""Turn a prompt template and a DataFrame into one rendered prompt per row.

Braces in a template follow three rules:

- `{name}` or `{name:spec}` where `name` is a column is replaced by that row's value.
- `{word}` that looks like a column name but is not one is an error, so a typo is caught before
  any model call.
- `{name:image}` and `{name:document}` send that row's file (a path, a URL or bytes) at that
  point in the prompt.
- Anything else in braces is literal text, so JSON can be written as it is. Doubling the braces
  (`{{...}}`) also means literal braces, as in `str.format`.
"""

import difflib
import re
from dataclasses import dataclass
from typing import TypeVar

from dflow._files import FILE_KINDS, Attachment, open_file
from dflow._frames import Frame
from dflow._rows import Failed, RowJob

# A brace group holding any of these is prose or JSON, never a column reference.
_LITERAL_CHARS = frozenset("\"'{},\n")


# Python's format mini-language: [[fill]align][sign][z][#][0][width][grouping][.precision][type].
# A known column followed by one of these is a placeholder even when it holds a comma or a
# fill space. A space as the sign is left out on purpose: `{column: 5}` is far more often prose.
_FORMAT_SPEC = re.compile(r"(.?[<>=^])?[+\-]?z?#?0?\d*[_,]?(\.\d+)?[a-zA-Z%]?")
# A date format such as "%d %b %Y" is one too.
_DATE_SPEC = re.compile(r"%[a-zA-Z]")


@dataclass(frozen=True)
class _Field:
    column: str
    spec: str


_Part = str | _Field
T = TypeVar("T")


def build_jobs(frame: Frame, template: str, limit: int | None = None) -> list[RowJob | Failed]:
    """One job per row, or ValueError if the template names a column that does not exist.

    A row whose cell cannot be used (a missing file, a value its format spec rejects)
    comes back as `Failed`, so the caller's error policy decides what happens to it. `limit`
    stops after that many rows.
    """
    parts = _parse(template, frozenset(frame.columns))
    used = dict.fromkeys(part.column for part in parts if isinstance(part, _Field))
    values = {name: frame.values(name) for name in used}
    rows = frame.height if limit is None else min(frame.height, limit)
    return [_job(row, parts, values) for row in range(rows)]


def _job(row: int, parts: list[_Part], values: dict[str, list[object]]) -> RowJob | Failed:
    try:
        pieces = [_render(part, values, row) for part in parts]
    except (OSError, TypeError, ValueError) as exc:
        return Failed(row, exc)
    if not any(isinstance(piece, Attachment) for piece in pieces):
        text = "".join(piece for piece in pieces if isinstance(piece, str))
        return RowJob(index=row, prompt=text, key=text)
    return RowJob(
        index=row,
        prompt=lambda: [p if isinstance(p, str) else p.load() for p in merge_text(pieces)],
        key="".join(p if isinstance(p, str) else p.tag for p in pieces),
    )


def _render(part: _Part, values: dict[str, list[object]], row: int) -> str | Attachment:
    if isinstance(part, str):
        return part
    value = values[part.column][row]
    if value is None:
        # An empty cell goes into the prompt as empty text, not as the word 'nan' or 'None'.
        return ""
    if part.spec in FILE_KINDS:
        return open_file(value, part.spec)  # type: ignore[arg-type]
    return format(value, part.spec)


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
    return merge_text(parts)


def _as_field(inner: str, known: frozenset[str]) -> _Field | None:
    """The column a brace group refers to, None if it is literal text, ValueError if a typo."""
    if inner in known:
        return _Field(inner, "")
    name, colon, spec = inner.partition(":")
    if (
        name in known
        and spec
        and (spec in FILE_KINDS or _FORMAT_SPEC.fullmatch(spec) or _DATE_SPEC.search(spec))
    ):
        return _Field(name, spec)
    if not inner.strip() or _LITERAL_CHARS & set(inner):
        return None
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


def merge_text(parts: list[str | T]) -> list[str | T]:
    """Join neighbouring pieces of text and drop empty ones."""
    merged: list[str | T] = []
    for part in parts:
        if isinstance(part, str) and merged and isinstance(merged[-1], str):
            merged[-1] += part
        elif part != "":
            merged.append(part)
    return merged
