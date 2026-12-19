"""The `dflow` command: add an LLM-generated column to a data file without writing Python."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, NoReturn

import pandas as pd

from dflow._runner import TokenBudgetExceeded
from dflow.core import DFlow

_TYPES: dict[str, type] = {"text": str, "int": int, "float": float, "bool": bool}

_READERS: dict[str, Callable[[Path], pd.DataFrame]] = {
    ".csv": pd.read_csv,
    ".tsv": lambda path: pd.read_csv(path, sep="\t"),
    ".jsonl": lambda path: pd.read_json(path, lines=True),
    ".json": pd.read_json,
    ".parquet": pd.read_parquet,
}
_WRITERS: dict[str, Callable[[pd.DataFrame, Path], object]] = {
    ".csv": lambda df, path: df.to_csv(path, index=False),
    ".tsv": lambda df, path: df.to_csv(path, sep="\t", index=False),
    ".jsonl": lambda df, path: df.to_json(path, orient="records", lines=True),
    ".json": lambda df, path: df.to_json(path, orient="records", indent=2),
    ".parquet": lambda df, path: df.to_parquet(path, index=False),
}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except KeyboardInterrupt:
        kept = (
            f"The rows that finished are in {args.cache}; run the same command to continue."
            if args.cache
            else "Run again with --cache FILE to keep the rows that finish."
        )
        _fail(f"interrupted. {kept}", code=130)
    except TokenBudgetExceeded as exc:
        kept = (
            f"The rows that finished are in {args.cache}."
            if args.cache
            else "Nothing was written. Add --cache FILE to keep answered rows for the next run, "
            "or --skip-failed to write the rows that finished."
        )
        _fail(f"{exc}. {kept}")
    except Exception as exc:
        notes = "".join(f"\n  {note}" for note in getattr(exc, "__notes__", []))
        _fail(f"{type(exc).__name__}: {exc}{notes}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dflow", description="Add an LLM-generated column to a data file."
    )
    run = parser.add_subparsers(dest="command", required=True).add_parser(
        "run",
        help="ask the model once per row and write the file with the new column",
        description=(
            "Ask the model once per row and write the file with the new column. "
            "Files can be .csv, .tsv, .jsonl, .json or .parquet. API keys are read from the "
            "provider's usual environment variable, such as OPENAI_API_KEY."
        ),
    )
    run.add_argument("input", type=Path, help="the file to read")
    run.add_argument(
        "--prompt",
        required=True,
        help='what to ask, e.g. "Summarise: {review}"; {name} is a column',
    )
    run.add_argument(
        "--out", type=Path, help="the file to write; not needed to preview or estimate"
    )
    run.add_argument(
        "--model",
        default=os.environ.get("DFLOW_MODEL"),
        help='e.g. "openai:gpt-6-luna"; defaults to the DFLOW_MODEL environment variable',
    )
    run.add_argument("--column", default="answer", help="name of the new column (default: answer)")
    run.add_argument("--type", choices=sorted(_TYPES), help="kind of answer (default: text)")
    run.add_argument("--labels", help='answer with one of these, e.g. "positive,negative,neutral"')
    run.add_argument("--system", help="instructions that apply to every row")
    run.add_argument(
        "--web-search", action="store_true", help="let the model search the web for each row"
    )
    run.add_argument("--web-fetch", action="store_true", help="let the model open web pages")
    run.add_argument("--cache", type=Path, help="keep answers in this file so a rerun resumes")
    run.add_argument("--token-budget", type=int, help="stop after using this many tokens")
    run.add_argument(
        "--batch",
        action="store_true",
        help="use the provider's batch API: cheaper, but answers take minutes to hours",
    )
    run.add_argument("--concurrency", type=int, default=8, help="calls at once (default: 8)")
    run.add_argument(
        "--skip-failed",
        action="store_true",
        help="leave a failed row empty and carry on; by default the first failure stops the run",
    )
    run.add_argument("--quiet", action="store_true", help="do not show progress")
    run.add_argument(
        "--preview",
        action="store_true",
        help="print the prompts for the first three rows and stop; no model is called",
    )
    run.add_argument(
        "--estimate",
        action="store_true",
        help="run five sample rows, print what the whole file would use, and stop",
    )
    return parser


def _run(args: argparse.Namespace) -> int:
    if args.preview:
        frame = _handler(_READERS, args.input)(args.input)
        for shown in DFlow(model=args.model or "test").preview(frame, prompt=args.prompt):
            print(shown)
            print("---")
        return 0
    if args.model is None:
        _fail("no model given. Pass --model or set the DFLOW_MODEL environment variable.")
    if args.type and args.labels:
        _fail("pass --type or --labels, not both: labels already say what the answer can be.")
    read = _handler(_READERS, args.input)
    if args.out is None and not args.estimate:
        _fail("no output file given. Pass --out FILE.")
    if args.out is not None and not args.estimate:
        _require_writable(args.out)
    write = _handler(_WRITERS, args.out) if args.out is not None else None

    flow = DFlow(
        model=args.model,
        concurrency=args.concurrency,
        cache=args.cache,
        token_budget=args.token_budget,
        batch=args.batch,
        progress=not args.quiet,
    )
    if args.estimate:
        print(
            flow.estimate(
                read(args.input),
                prompt=args.prompt,
                output_type=_output_type(args),
                system_prompt=args.system,
                on_error="null" if args.skip_failed else "raise",
                web_search=args.web_search,
                web_fetch=args.web_fetch,
            )
        )
        return 0
    assert write is not None
    result = flow.map_column(
        read(args.input),
        prompt=args.prompt,
        output_column=args.column,
        output_type=_output_type(args),
        system_prompt=args.system,
        on_error="null" if args.skip_failed else "raise",
        web_search=args.web_search,
        web_fetch=args.web_fetch,
    )
    write(result, args.out)
    print(f"dflow: wrote {args.out} ({flow.usage})", file=sys.stderr)
    return 0


def _output_type(args: argparse.Namespace) -> Any:
    if args.labels:
        labels = tuple(label.strip() for label in args.labels.split(",") if label.strip())
        return Literal[labels]  # type: ignore[valid-type]
    return _TYPES[args.type or "text"]


def _handler(handlers: dict[str, Any], path: Path) -> Any:
    try:
        return handlers[path.suffix.lower()]
    except KeyError:
        _fail(f"cannot tell the file type of {path}. Use one of: {', '.join(handlers)}.")


def _require_writable(out: Path) -> None:
    """Stop now if the output cannot be written, not after every row has been paid for."""
    existed = out.exists()
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.open("a").close()
    except OSError as exc:
        _fail(f"cannot write {out}: {exc}")
    if not existed:
        out.unlink()


def _fail(message: str, code: int = 1) -> NoReturn:
    print(f"dflow: {message}", file=sys.stderr)
    raise SystemExit(code)
