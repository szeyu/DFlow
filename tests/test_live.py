"""One tiny real model call. Runs only when DFLOW_LIVE=1 (set by `just smoke`) and a provider key
is set in the environment or .env, so the ordinary test run never spends money.

Pick the model with DFLOW_LIVE_MODEL, e.g. DFLOW_LIVE_MODEL=anthropic:claude-haiku-5-5.
The provider's SDK must be installed: `uv run --extra openai pytest tests/test_live.py`.
"""

import importlib.util
import os
from typing import Literal

import pandas as pd
import pytest
from dotenv import load_dotenv

from dflow import DFlow

load_dotenv()

# (model, env vars that hold its key, module its SDK provides)
CANDIDATES = [
    ("openai:gpt-6-luna", ["OPENAI_API_KEY"], "openai"),
    ("anthropic:claude-haiku-5-5", ["ANTHROPIC_API_KEY"], "anthropic"),
    ("google:gemini-3.5-flash-lite", ["GOOGLE_API_KEY", "GEMINI_API_KEY"], "google.genai"),
    ("openrouter:openai/gpt-6-luna", ["OPENROUTER_API_KEY"], "openai"),
]


def _pick_model() -> str:
    if os.environ.get("DFLOW_LIVE") != "1":
        pytest.skip("live test is opt-in; run `just smoke`")
    if chosen := os.environ.get("DFLOW_LIVE_MODEL"):
        return chosen
    for model, env_vars, _sdk in CANDIDATES:
        if any(os.environ.get(v) for v in env_vars):
            return model
    pytest.skip("no provider API key set; live test skipped")


def _sdk_installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def test_one_real_call() -> None:
    model = _pick_model()
    sdk = next((s for m, _e, s in CANDIDATES if m == model), None)
    if sdk is not None and not _sdk_installed(sdk):
        pytest.skip(f"{model} needs its SDK; run with the matching --extra")

    df = pd.DataFrame({"review": ["I love this lamp, it is perfect."]})
    out = DFlow(model=model).map_column(
        df,
        prompt="Sentiment of this review: {review}",
        output_column="sentiment",
        output_type=Literal["positive", "negative", "neutral"],
    )

    assert out["sentiment"].tolist() == ["positive"]
