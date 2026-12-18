from collections.abc import Mapping
from typing import Any

from pydantic_ai.models import Model, infer_model, parse_model_id
from pydantic_ai.providers import Provider, infer_provider, infer_provider_class

# Which dflow extra installs the SDK behind a model-string prefix. Pydantic AI's own error
# names its extra (e.g. `pydantic-ai-slim[openai]` for OpenRouter), which is not what a dflow
# user should install. Prefixes not listed fall back to Pydantic AI's message.
_EXTRA_FOR_PREFIX = {
    "openai": "openai",
    "openai-chat": "openai",
    "openai-responses": "openai",
    "ollama": "openai",
    "anthropic": "anthropic",
    "google": "google",
    "google-cloud": "google",
    "openrouter": "openrouter",
    "typesafe": "typesafe",
}


def resolve_model(model: Model | str, api_keys: Mapping[str, str] | None = None) -> Model:
    """Turn a model string into a Model, naming the dflow extra to install if its SDK is missing."""
    if isinstance(model, Model):
        return model
    prefix, _ = parse_model_id(model)
    keys = dict(api_keys or {})

    def provider_factory(name: str) -> Provider[Any]:
        if name in keys:
            return infer_provider_class(name)(api_key=keys[name])  # type: ignore[call-arg]
        return infer_provider(name)

    try:
        if prefix is not None and prefix in keys:
            return infer_model(model, provider_factory=provider_factory)
        return infer_model(model)
    except ImportError as exc:
        extra = _EXTRA_FOR_PREFIX.get(prefix or "")
        if extra is None:
            raise
        raise ImportError(
            f"Model {model!r} needs a provider SDK that is not installed. "
            f'Install it with: pip install "dflow-llm[{extra}]"  (or: uv add "dflow-llm[{extra}]")'
        ) from exc
