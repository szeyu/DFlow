"""One call's settings as plain data: what is asked of the model, and the limits it runs under."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic_ai.models import Model

ErrorPolicy = Literal["raise", "null"]


@dataclass(frozen=True)
class Ask:
    """What is asked of the model: everything, besides the prompt, that decides an answer.

    An answer is cached under these fields and the prompt, so a new setting that changes
    answers belongs here, and one that does not belongs in `Limits`.
    """

    model: Model
    system_prompt: str | None
    output_type: Any
    web_search: bool | int = False
    """True lets a row search the web; a number also caps its searches, where the model's
    provider supports a cap."""
    web_fetch: bool = False

    def __post_init__(self) -> None:
        if self.web_search < 0:
            raise ValueError("web_search must be True, False or a number of searches from 0 up")


@dataclass(frozen=True)
class Limits:
    """How a call is run: how fast, how far, and what happens when a row fails."""

    concurrency: int
    max_retries: int
    on_error: ErrorPolicy = "raise"
    cache: Path | None = None
    progress: bool = False
    token_budget: int | None = None
    ask_repeats: bool = False
    """Send every row, even when an earlier row in the call asks exactly the same thing."""
    batch: bool = False
    """Send the rows through the provider's batch API: cheaper, and slower to come back."""

    def __post_init__(self) -> None:
        if self.on_error not in get_args(ErrorPolicy):
            raise ValueError(f"on_error must be 'raise' or 'null', got {self.on_error!r}")
        if self.concurrency < 1:
            raise ValueError("concurrency must be at least 1")
        if self.max_retries < 0:
            raise ValueError("max_retries must be 0 or more")
        if self.token_budget is not None and self.token_budget < 1:
            raise ValueError("token_budget must be at least 1, or None for no limit")


@dataclass(frozen=True)
class MapSpec:
    """One call's settings."""

    ask: Ask
    limits: Limits
