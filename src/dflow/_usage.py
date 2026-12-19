"""What a run cost: how many rows were asked and how many tokens they used."""

import functools
import threading
from dataclasses import dataclass
from decimal import Decimal

from dflow._rows import Answered, Failed, RowResult


@dataclass(frozen=True)
class Usage:
    """Rows processed and tokens used, for one call or added up over several.

    Tokens are what the provider reported for the answers DFlow kept. Rows answered from the
    cache, rows that repeat an earlier row's question, and rows that failed count as rows but
    add no tokens.
    """

    rows: int = 0
    from_cache: int = 0
    repeated: int = 0
    failed: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: Decimal | None = None
    """Estimated cost in US dollars of the calls whose price is known, or None when no call had
    a known price. The prices come from Pydantic AI; treat the figure as an estimate."""

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            rows=self.rows + other.rows,
            from_cache=self.from_cache + other.from_cache,
            repeated=self.repeated + other.repeated,
            failed=self.failed + other.failed,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cost=_add_costs(self.cost, other.cost),
        )

    def __str__(self) -> str:
        asides = [
            f"{count:,} {label}"
            for count, label in (
                (self.from_cache, "from cache"),
                (self.repeated, "repeated"),
                (self.failed, "failed"),
            )
            if count
        ]
        detail = f" ({', '.join(asides)})" if asides else ""
        cost = "" if self.cost is None else f", about ${dollars(self.cost)}"
        return (
            f"{self.rows:,} {'row' if self.rows == 1 else 'rows'}{detail}: "
            f"{self.input_tokens:,} input tokens, "
            f"{self.output_tokens:,} output tokens{cost}"
        )


def summarise(results: list[RowResult]) -> Usage:
    answered = [r for r in results if isinstance(r, Answered)]
    return Usage(
        rows=len(results),
        from_cache=sum(r.from_cache for r in answered),
        repeated=sum(r.repeated for r in answered),
        failed=sum(isinstance(r, Failed) for r in results),
        input_tokens=sum(r.input_tokens for r in answered),
        output_tokens=sum(r.output_tokens for r in answered),
        cost=functools.reduce(_add_costs, (r.cost for r in answered), None),
    )


def _add_costs(a: Decimal | None, b: Decimal | None) -> Decimal | None:
    if a is None or b is None:
        return a if b is None else b
    return a + b


def dollars(cost: Decimal) -> str:
    """Cents for amounts from a cent up, otherwise two significant digits."""
    if cost >= Decimal("0.01") or cost <= 0:
        return f"{cost:,.2f}"
    return f"{round(cost, 1 - cost.adjusted()).normalize():f}"


class Meter:
    """The running total of what a DFlow object has used, shared by all its calls."""

    def __init__(self) -> None:
        self.total = Usage()
        self.lock = threading.Lock()

    def call(self) -> "CallMeter":
        return CallMeter(self)


class CallMeter:
    """What one call has used so far. Each finished row is added at once, to the call and to
    the shared total, so a budget sees spending by calls running at the same time and nothing
    is lost when a call ends early."""

    def __init__(self, meter: Meter) -> None:
        self._meter = meter
        self.used = Usage()

    def add(self, result: RowResult) -> None:
        one = summarise([result])
        # Calls on different threads may share one flow, and `+=` on its total is two steps.
        with self._meter.lock:
            self.used += one
            self._meter.total += one

    @property
    def tokens_spent(self) -> int:
        total = self._meter.total
        return total.input_tokens + total.output_tokens


@dataclass(frozen=True)
class Estimate:
    """What a full run is expected to use, scaled up from a few rows that were really run."""

    rows: int
    """Rows in the DataFrame."""
    calls: int
    """Model calls the full run would make; fewer than `rows` when rows repeat."""
    sampled: int
    """Rows that were run to make the estimate."""
    input_tokens: int
    output_tokens: int
    cost: Decimal | None = None
    """Estimated cost in US dollars, or None when the model's price is not known."""

    @classmethod
    def scaled(cls, used: Usage, *, rows: int, calls: int, sampled: int) -> "Estimate":
        factor = Decimal(calls) / Decimal(sampled) if sampled else Decimal(0)
        return cls(
            rows=rows,
            calls=calls,
            sampled=sampled,
            input_tokens=round(used.input_tokens * factor),
            output_tokens=round(used.output_tokens * factor),
            cost=None if used.cost is None else used.cost * factor,
        )

    def __str__(self) -> str:
        cost = "" if self.cost is None else f", about ${dollars(self.cost)}"
        return (
            f"{self.rows:,} {'row' if self.rows == 1 else 'rows'}: about "
            f"{self.input_tokens:,} input tokens, {self.output_tokens:,} output tokens{cost} "
            + (
                f"(from {self.sampled:,} sample {'row' if self.sampled == 1 else 'rows'})"
                if self.sampled
                else "(nothing is left to ask)"
            )
        )
