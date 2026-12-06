# SPDX-License-Identifier: Apache-2.0
"""Real input data requests from prompts, read by a real LLM, through the agent.

Runs only with ``--config=<platform config>``, and only when
``CHILTEPIN_TEST_LLM_ENV`` names a file the ``service`` resource reads before
its tasks, holding what the model needs, as for the mesh agent's prompt test,
``test_mpas_mesh_from_prompt.py``. ``CHILTEPIN_TEST_LLM_MODEL`` names the
model, by default Claude Sonnet 5.5 on Bedrock, and
``CHILTEPIN_TEST_LLM_REASONING`` its reasoning effort, if any. CI tests with
qwen3:8b in Ollama. The prompts name what they ask for, so a small model
reads them. The ``service`` resource needs chiltepin with the ``llm`` extra,
and sends HEAD requests to the stores, downloading nothing.
"""

import datetime as dt
import os
from pathlib import Path

import pytest

SETTINGS = os.environ.get("CHILTEPIN_TEST_LLM_ENV")
MODEL = os.environ.get(
    "CHILTEPIN_TEST_LLM_MODEL", "bedrock/us.anthropic.claude-sonnet-5-5"
)
REASONING = os.environ.get("CHILTEPIN_TEST_LLM_REASONING") or None

pytestmark = pytest.mark.skipif(
    not SETTINGS, reason="CHILTEPIN_TEST_LLM_ENV names no file of model settings"
)


def day(days_from_today):
    """Return a day, as YYYYMMDD, some days from today in UTC."""
    today = dt.datetime.now(dt.timezone.utc).date()
    return (today + dt.timedelta(days=days_from_today)).strftime("%Y%m%d")


@pytest.mark.asyncio
async def test_real_requests_from_prompts(mesh_test_directory, launch_input_data_agent):
    settings = str(Path(SETTINGS).expanduser())
    assert Path(settings).is_file()
    stage = str(mesh_test_directory / "stage")
    options = {"model": MODEL, "reasoning_effort": REASONING}
    async with launch_input_data_agent(
        "prompt", service_environment=[f"source {settings}"]
    ) as agent:
        # Relative days, a named grid, and a global run, resolved
        globe = await agent.resolve_input_data(
            {
                "prompt": "GFS data to initialize a global 24 hour forecast at "
                "12Z yesterday, on the 1 degree grid",
                "output_path": stage,
                **options,
            }
        )
        # Another source, a product, boundaries and their interval
        regional = await agent.input_data_request_from_prompt(
            "RAP initial and boundary conditions for a 12 hour limited-area "
            "forecast starting at 06Z two days ago, with boundaries every 3 "
            "hours, on the 32 km awip32 grid",
            MODEL,
            reasoning_effort=REASONING,
        )

    assert globe["request"]["source"] == "GFS"
    assert globe["request"]["grid"] == "1p00"
    assert globe["request"]["yyyymmddhh"] == day(-1) + "12"
    assert globe["ics_or_lbcs"] == "ics"
    assert globe["complete"] is True
    (file,) = globe["cycles"][0]["files"]
    assert file["path"] == (f"{stage}/{day(-1)}12/ics/gfs.t12z.pgrb2.1p00.f000")

    request = regional["request"]
    assert request["source"] == "RAP" and request["grid"] == "awip32"
    assert request["yyyymmddhh"] == day(-2) + "06"
    assert request["ics_or_lbcs"] == "both"
    assert request["forecast_length"] == 12 and request["lbc_interval_hours"] == 3
    assert "output_path" not in request
    assert regional["defaults"] == {}
