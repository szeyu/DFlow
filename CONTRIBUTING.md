# Contributing to DFlow

## Development setup

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
just setup          # create .venv with dev tools (no provider SDKs)
just test           # offline tests; never makes a real call
just lint           # ruff check + format check
just typecheck      # pyright over the library, tests, examples and scripts
just fmt            # apply ruff fixes and formatting
just example test   # run the skill examples offline; `just example` uses a real model
just smoke          # one real model call; needs a key in the environment or .env
just check-install  # build the wheel and test the bare install and every extra in clean envs
just build          # sdist and wheel into dist/
```

## Releasing

Releases are published by `.github/workflows/publish.yml` when a GitHub release is published,
using PyPI Trusted Publishing, so no PyPI token is stored in the repository.

One-time setup:

1. On PyPI, open Account settings, then Publishing, and add a pending publisher (or, if the
   `dflow-llm` project already belongs to you, add a publisher on the project's settings page)
   with: project name `dflow-llm`, owner `szeyu`, repository `DFlow`, workflow `publish.yml`,
   environment `pypi`.
2. On GitHub, open the repository's Settings, then Environments, and create an environment named
   `pypi`. Optionally require a reviewer for it.

To release: bump `version` in `pyproject.toml`, push, then publish a GitHub release.
