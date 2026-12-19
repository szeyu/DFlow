"""Build the wheel and install it, once per extra, into throwaway uv environments.

For each install it checks that the expected provider SDKs import, that the others are absent,
and that an offline map_column run with a Pydantic AI function model works.

Usage: uv run python scripts/check_install.py [--python 3.14] [--extras openai,google]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

SDK_MODULES = {
    "openai": "openai",
    "anthropic": "anthropic",
    "google": "google.genai",
    "typesafe": "typesafe_sdk",
}

# extra -> SDK modules it must install. openrouter talks to OpenRouter through the openai SDK.
EXPECTED = {
    "": [],
    "openai": ["openai"],
    "anthropic": ["anthropic"],
    "google": ["google.genai"],
    "openrouter": ["openai"],
    "typesafe": ["typesafe_sdk"],
    "all": sorted(SDK_MODULES.values()),
}

PROBE = r"""
import importlib, importlib.util, json, sys
from pathlib import Path

expected, forbidden, extra = json.loads(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]

import dflow
assert Path(dflow.__file__).is_relative_to(sys.prefix), f"dflow imported from {dflow.__file__}"

for name in expected:
    importlib.import_module(name)

def present(name):
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False

leaked = [name for name in forbidden if present(name)]
assert not leaked, f"unexpected SDKs installed: {leaked}"

import pandas as pd
from pydantic_ai.messages import ModelResponse, TextPart
from pydantic_ai.models.function import FunctionModel
from dflow import DFlow

def respond(messages, info):
    return ModelResponse(parts=[TextPart(messages[0].parts[-1].content.upper())])

out = DFlow(model=FunctionModel(respond)).map_column(
    pd.DataFrame({"review": ["ok", "fine"]}), prompt="{review}", output_column="x"
)
assert out["x"].tolist() == ["OK", "FINE"], out

if extra == "":
    try:
        DFlow(model="anthropic:claude-haiku-5-5").map_column(
            pd.DataFrame({"review": ["a"]}), prompt="{review}", output_column="x"
        )
    except ImportError as exc:
        assert 'pip install "dflow-llm[anthropic]"' in str(exc), exc
    else:
        raise AssertionError("bare install resolved an anthropic model")

# Each extra's README model strings must resolve with a key passed via api_keys, and fail
# with Pydantic AI's missing-key error without one. Resolution happens even for an empty frame.
from pydantic_ai.exceptions import UserError
import os

MODELS = {
    "openai": ["openai:gpt-6-luna", "ollama:llama3.2"],
    "anthropic": ["anthropic:claude-haiku-5-5"],
    "google": ["google:gemini-3.5-flash-lite"],
    "openrouter": ["openrouter:openai/gpt-6-luna"],
    "typesafe": ["typesafe:jev-latest"],
}
MODELS["all"] = [m for models in MODELS.values() for m in models]
empty = pd.DataFrame({"review": pd.Series([], dtype=str)})
for model in MODELS.get(extra, []):
    prefix = model.split(":")[0]
    if prefix == "ollama":
        os.environ["OLLAMA_BASE_URL"] = "http://127.0.0.1:11434/v1"
    else:
        try:
            DFlow(model=model).map_column(empty, prompt="{review}", output_column="x")
        except UserError:
            pass
        else:
            raise AssertionError(f"{model} resolved without a key")
    DFlow(model=model, api_keys={prefix: "placeholder"}).map_column(
        empty, prompt="{review}", output_column="x"
    )

print("ok")
"""

KEY_VARS = {
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "OPENROUTER_API_KEY",
    "TYPESAFE_API_KEY",
    "OLLAMA_BASE_URL",
}


def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kwargs)  # type: ignore[call-overload]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", default=f"{sys.version_info.major}.{sys.version_info.minor}")
    parser.add_argument("--extras", default=",".join(EXPECTED), help="comma list; '' is bare")
    args = parser.parse_args()
    extras = [e.strip() for e in args.extras.split(",")]

    probe_env = {k: v for k, v in os.environ.items() if k not in KEY_VARS}
    probe_env |= {"PYDANTIC_AI_NO_BANNER": "1", "PYDANTIC_AI_NO_VERSION_CHECK": "1"}

    failures = 0
    with tempfile.TemporaryDirectory(prefix="dflow-check-") as tmp_name:
        tmp = Path(tmp_name)
        run(["uv", "build", "--wheel", "--out-dir", str(tmp / "dist")], cwd=ROOT)
        wheel = next((tmp / "dist").glob("dflow_llm-*.whl"))
        probe = tmp / "probe.py"
        probe.write_text(PROBE)
        print(f"wheel: {wheel.name}  python: {args.python}")

        for extra in extras:
            label = extra or "(bare)"
            env_dir = tmp / f"env-{extra or 'bare'}"
            python = env_dir / "bin" / "python"
            requirement = f"{wheel}[{extra}]" if extra else str(wheel)
            expected = EXPECTED[extra]
            # polars is never a dependency: a polars user already has it installed.
            forbidden = [m for m in SDK_MODULES.values() if m not in expected] + ["polars"]
            try:
                run(["uv", "venv", "--quiet", "--python", args.python, str(env_dir)], cwd=tmp)
                run(["uv", "pip", "install", "--quiet", "--python", str(python), requirement])
                probe_args = [json.dumps(expected), json.dumps(forbidden), extra]
                run(
                    [str(python), "-I", str(probe), *probe_args],
                    cwd=tmp,
                    env=probe_env,
                )
                # The `dflow` command is installed and starts.
                run([str(env_dir / "bin" / "dflow"), "run", "--help"], cwd=tmp, env=probe_env)
                print(f"PASS {label:12} imports {expected or 'no SDK'}; absent {forbidden}")
            except subprocess.CalledProcessError as exc:
                failures += 1
                detail = (exc.stderr or exc.stdout or "").strip().splitlines()[-5:]
                print(f"FAIL {label:12} " + " | ".join(detail))

    print(f"{len(extras) - failures} passed, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
