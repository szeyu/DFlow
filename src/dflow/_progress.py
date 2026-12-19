"""Show how far a run has got: a tqdm bar when tqdm is installed, plain lines otherwise."""

import sys
from typing import Any, Protocol


class Progress(Protocol):
    def advance(self) -> None:
        """One more row is finished, whether answered, read from the cache or failed."""
        ...

    def close(self) -> None: ...


def open_progress(total: int, enabled: bool) -> Progress:
    if not enabled or total == 0:
        return _Silent()
    try:
        from tqdm.auto import tqdm
    except ImportError:
        return _PlainLines(total)
    return _TqdmBar(tqdm(total=total, desc="DFlow", unit="row"))


class _Silent:
    def advance(self) -> None:
        pass

    def close(self) -> None:
        pass


class _TqdmBar:
    def __init__(self, bar: Any) -> None:
        self._bar = bar

    def advance(self) -> None:
        self._bar.update(1)

    def close(self) -> None:
        self._bar.close()


class _PlainLines:
    """About ten lines over a whole run, so a log file is not flooded."""

    def __init__(self, total: int) -> None:
        self._total = total
        self._done = 0
        self._step = max(1, total // 10)

    def advance(self) -> None:
        self._done += 1
        if self._done % self._step == 0 or self._done == self._total:
            print(f"DFlow: {self._done}/{self._total} rows", file=sys.stderr, flush=True)

    def close(self) -> None:
        pass
