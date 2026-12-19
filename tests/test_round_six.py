import datetime
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pandas as pd
import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from dflow import DFlow


def test_a_column_name_followed_by_a_space_is_still_literal_text() -> None:
    df = pd.DataFrame({"n": [3], "a": ["x"]})
    flow = DFlow(model="test")

    prompt = "Reply like {n: 5} or {a: b} or {n: } or {n: d}"

    assert flow.preview(df, prompt=prompt) == [prompt]
    assert flow.preview(df, prompt="{n: >4}|{n:+d}|{n:,}") == ["   3|+3|3"]


def test_date_formats_with_spaces_and_commas_are_applied() -> None:
    df = pd.DataFrame({"when": [datetime.datetime(2026, 12, 19, 9, 5)]})

    shown = DFlow(model="test").preview(df, prompt="{when:%d %b %Y}|{when:%b %d, %Y}|{when:%H:%M}")

    assert shown == ["19 Dec 2026|Dec 19, 2026|09:05"]


def test_last_run_after_compare_covers_every_model() -> None:
    def respond(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        return ModelResponse(
            parts=[TextPart("ok")], usage=RequestUsage(input_tokens=10, output_tokens=2)
        )

    one, two = FunctionModel(respond, model_name="one"), FunctionModel(respond, model_name="two")
    flow = DFlow(model=one)
    df = pd.DataFrame({"review": ["a", "b"], "label": ["ok", "ok"]})

    flow.compare(df, prompt="{review}", expected="label", models=[one, two])

    assert (flow.last_run.rows, flow.last_run.input_tokens) == (4, 40)


@pytest.mark.skipif(sys.platform == "win32", reason="sends a POSIX signal")
@pytest.mark.parametrize("how", ["taskgroup", "create_task"])
def test_one_ctrl_c_stops_a_sync_call_made_in_a_child_task(tmp_path: Path, how: str) -> None:
    script = tmp_path / "run.py"
    script.write_text(
        textwrap.dedent(
            f"""
            import asyncio
            import pandas as pd
            from pydantic_ai.messages import ModelResponse, TextPart
            from pydantic_ai.models.function import FunctionModel
            from dflow import DFlow

            sent = []

            async def respond(messages, info):
                sent.append(1)
                await asyncio.sleep(0.3)
                return ModelResponse(parts=[TextPart("ok")])

            async def work():
                df = pd.DataFrame({{"review": [f"r{{i}}" for i in range(40)]}})
                print("started", flush=True)
                DFlow(model=FunctionModel(respond), concurrency=2).map_column(
                    df, prompt="{{review}}", output_column="x"
                )

            async def main():
                if "{how}" == "taskgroup":
                    async with asyncio.TaskGroup() as group:
                        group.create_task(work())
                else:
                    task = asyncio.create_task(work())
                    await asyncio.sleep(0)
                    await asyncio.sleep(60)

            try:
                asyncio.run(main())
            except BaseException as exc:
                print("stopped", type(exc).__name__, len(sent), flush=True)
            else:
                print("finished", len(sent), flush=True)
            """
        )
    )
    process = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "started"
    time.sleep(1.0)
    process.send_signal(signal.SIGINT)
    last = process.communicate(timeout=40)[0].strip().splitlines()[-1].split()

    assert last[0] == "stopped"
    assert int(last[-1]) < 40
