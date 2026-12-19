"""What a run cost: how many rows were asked and how many tokens they used."""

from dataclasses import dataclass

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

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            rows=self.rows + other.rows,
            from_cache=self.from_cache + other.from_cache,
            repeated=self.repeated + other.repeated,
            failed=self.failed + other.failed,
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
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
        return (
            f"{self.rows:,} {'row' if self.rows == 1 else 'rows'}{detail}: "
            f"{self.input_tokens:,} input tokens, "
            f"{self.output_tokens:,} output tokens"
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
    )
