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

from dflow._spec import Ask

MISS: Final = object()
"""Returned by `AnswerCache.lookup` when there is no stored answer; None can be a real answer."""


class AnswerCache:
    def __init__(self, path: Path, ask: Ask) -> None:
        self._path = path
        try:
            self._adapter: TypeAdapter[Any] = TypeAdapter(ask.output_type)
            schema = self._adapter.json_schema()
        except Exception as exc:
            raise TypeError(
                f"cache= cannot store answers of output_type {ask.output_type!r}; use a plain "
                "type, "
                "a Literal or a pydantic model, or leave the cache off for this call."
            ) from exc
        self._scope = [ask.model.model_id, ask.system_prompt, schema]
        if ask.web_search or ask.web_fetch:
            # Added only when the web is used, so answers stored before this option still match.
            self._scope.append({"web_search": ask.web_search, "web_fetch": ask.web_fetch})
        self._stored = _load(path)
        # Whether the file can be written is found out now, and raised by `require_writable`
        # before a row is paid for. A cache that only has to be read may be read-only.
        self._unwritable: OSError | None = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as file:
                if _ends_mid_line(path):
                    # A line cut short by a crash would swallow the next answer stored.
                    file.write("\n")
        except OSError as exc:
            self._unwritable = exc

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

    def require_writable(self) -> None:
        """Raise if answers cannot be stored. Called when a row is about to be sent."""
        if self._unwritable is not None:
            raise OSError(
                f"the cache file {self._path} cannot be written: {self._unwritable}"
            ) from self._unwritable

    def store(self, prompt: str, value: Any) -> None:
        key = self._key(prompt)
        plain = self._adapter.dump_python(value, mode="json")
        self._stored[key] = plain
        with self._path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"key": key, "value": plain}, ensure_ascii=False) + "\n")

    def _key(self, prompt: str) -> str:
        identity = json.dumps([*self._scope, prompt], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def _ends_mid_line(path: Path) -> bool:
    with path.open("rb") as file:
        if file.seek(0, 2) == 0:
            return False
        file.seek(-1, 2)
        return file.read(1) != b"\n"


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
