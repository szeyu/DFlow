# Task runner for dflow. Run `just` to list recipes.

default:
    @just --list

# Create .venv with dev tools (no provider SDKs, so the missing-SDK tests stay meaningful)
setup:
    uv sync

# Offline test suite; the live test only runs under `just smoke`
test *args:
    uv run pytest {{args}}

lint:
    uv run ruff check .
    uv run ruff format --check .

fmt:
    uv run ruff check --fix .
    uv run ruff format .

# Type-check the library, tests, examples and scripts (needs `just setup` first)
typecheck:
    uvx pyright@1.1.414 --pythonpath .venv/bin/python src tests skills scripts

# Run the skill examples. `just example test` runs them offline with Pydantic AI's TestModel.
example model="openai:gpt-6-luna":
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/basic_sentiment.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/typed_labels.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/multi_column.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/decision_model.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/polars_frame.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/resume_long_run.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/image_column.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/pdf_invoices.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/filter_then_reply.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/rubric_scoring.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/score_a_prompt.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/answer_with_reason.py
    DFLOW_MODEL={{model}} uv run --all-extras skills/dflow/examples/checked_answers.py
    DFLOW_JUDGE={{model}} DFLOW_WRITER={{model}} uv run --all-extras skills/dflow/examples/two_models.py

# One small real model call. Needs a key in the environment or .env; DFLOW_LIVE_MODEL picks the model.
smoke:
    DFLOW_LIVE=1 uv run --all-extras pytest tests/test_live.py -rs -v

# Build the wheel and install it per extra into throwaway environments
check-install *args:
    uv run python scripts/check_install.py {{args}}

build:
    rm -rf dist
    uv build

# Manual upload. Releases normally go through .github/workflows/publish.yml (Trusted Publishing).
publish: build
    uv publish
