"""Answers already paid for, kept in a JSON-lines file so a rerun does not ask for them again.

An answer is stored under a key made from everything that decides it: the model, the system
prompt, the output type, whether it may use the web, and the rendered prompt. Change any of
them and the row is asked again.
Each answer is appended as soon as it arrives, so a run that is interrupted keeps what it finished.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Final

from pydantic import TypeAdapter, ValidationError

MISS: Final = object()
"""Returned by `AnswerCache.lookup` when there is no stored answer; None can be a real answer."""


class AnswerCache:
    def __init__(
        self,
        path: Path,
        *,
        model_id: str,
        system_prompt: str | None,
        output_type: Any,
        web: tuple[bool | int, bool] = (False, False),
    ) -> None:
        self._path = path
        try:
            self._adapter: TypeAdapter[Any] = TypeAdapter(output_type)
            schema = self._adapter.json_schema()
        except Exception as exc:
            raise TypeError(
                f"cache= cannot store answers of output_type {output_type!r}; use a plain type, "
                "a Literal or a pydantic model, or leave the cache off for this call."
            ) from exc
        self._scope = [model_id, system_prompt, schema]
        if any(web):
            # Added only when the web is used, so answers stored before this option still match.
            self._scope.append({"web_search": web[0], "web_fetch": web[1]})
        self._stored = _load(path)

    def lookup(self, prompt: str) -> Any:
        """The stored answer for this prompt, or `MISS`.

        An entry that no longer fits the output type (the type's rules changed, or the file
        was edited) is a miss too, so the row is asked again and the entry replaced.
        """
        stored = self._stored.get(self._key(prompt), MISS)
        if stored is MISS:
            return MISS
        try:
            return self._adapter.validate_python(stored)
        except ValidationError:
            return MISS

    def store(self, prompt: str, value: Any) -> None:
        key = self._key(prompt)
        plain = self._adapter.dump_python(value, mode="json")
        self._stored[key] = plain
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"key": key, "value": plain}, ensure_ascii=False) + "\n")

    def _key(self, prompt: str) -> str:
        identity = json.dumps([*self._scope, prompt], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    stored: dict[str, Any] = {}
    if not path.exists():
        return stored
    with path.open(encoding="utf-8") as file:
        for line in file:
            try:
                entry = json.loads(line)
                stored[entry["key"]] = entry["value"]
            except (json.JSONDecodeError, KeyError, TypeError):
                # A line cut short by a crash mid-write; that row is simply asked again.
                continue
    return stored
