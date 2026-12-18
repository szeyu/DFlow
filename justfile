# Task runner for dflow. Run `just` to list recipes.

default:
    @just --list

# Create .venv with dev tools (no provider SDKs, so the missing-SDK tests stay meaningful)
setup:
    uv sync

# Offline test suite; the live test skips itself without an API key
test *args:
    uv run pytest {{args}}

lint:
    uv run ruff check .
    uv run ruff format --check .

fmt:
    uv run ruff check --fix .
    uv run ruff format .

# Run the skill examples. `just example test` runs them offline with Pydantic AI's TestModel.
example model="openai:gpt-6-luna":
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/basic_sentiment.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/typed_labels.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/multi_column.py

# One small real model call. Needs a key in the environment or .env; DFLOW_LIVE_MODEL picks the model.
smoke:
    uv run --all-extras pytest tests/test_live.py -rs -v

# Build the wheel and install it per extra into throwaway environments
check-install *args:
    uv run python scripts/check_install.py {{args}}

build:
    rm -rf dist
    uv build

# Manual upload. Releases normally go through .github/workflows/publish.yml (Trusted Publishing).
publish: build
    uv publish
