# SPDX-License-Identifier: Apache-2.0
"""Real requests for input data, resolved by a launched input data agent.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to NOAA's data on Amazon Web Services and to
NCEP's NOMADS server. Only HEAD requests are sent, so nothing is downloaded.
"""

import datetime as dt
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

# The hours from 2021030100 to 2024060112, so the range has just those two
ONE_STEP = (
    int((dt.datetime(2024, 6, 1, 12) - dt.datetime(2021, 3, 1)).total_seconds()) // 3600
)


@pytest.fixture(scope="module")
def launch_input_data_agent(config_file, mesh_test_directory):
    """Return a function that launches an InputDataAgent with the platform's service."""
    import chiltepin.configure
    from chiltepin import AgentRuntime, Workflow
    from chiltepin.agents.data import InputDataAgent

    directory = mesh_test_directory

    @asynccontextmanager
    async def launch(tag, **agent_kwargs):
        platform = chiltepin.configure.parse_file(config_file)
        src = Path(__file__).parent.parent.resolve() / "src"
        service = dict(platform["service"])
        service["environment"] = list(service.get("environment", [])) + [
            f"export PYTHONPATH={src}${{PYTHONPATH:+:$PYTHONPATH}}"
        ]
        workflow = Workflow(
            {"agent-executor": {"provider": "localhost"}},
            run_dir=str(directory / f"runinfo-{tag}"),
        )
        with workflow:
            runtime = AgentRuntime(workflow)
            async with await runtime.manager() as manager:
                yield await manager.launch(
                    InputDataAgent,
                    executor="agent-executor",
                    kwargs=agent_kwargs,
                    agent_workflow_config={"service": service},
                    agent_workflow_run_dir=str(directory / f"agent-runinfo-{tag}"),
                )

    return launch


@pytest.mark.asyncio
async def test_real_gfs_requests_are_resolved(
    mesh_test_directory, launch_input_data_agent
):
    stage = str(mesh_test_directory / "stage")
    # A cycle NOMADS no longer keeps, and one before GFS v16, whose files on
    # AWS are not under atmos/
    archived = {
        "first_cycle": "2021030100",
        "last_cycle": "2024060112",
        "cycle_frequency_hours": ONE_STEP,
        "ics_or_lbcs": "both",
        "forecast_length": 12,
        "lbc_interval_hours": 6,
        "grid": "1p00",
        "output_path": stage,
    }
    # A recent cycle, which NOMADS has too
    recent_day = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=2)
    recent = {
        "yyyymmddhh": recent_day.strftime("%Y%m%d") + "12",
        "ics_or_lbcs": "ics",
        "grid": "1p00",
        "stores": ["nomads", "aws"],
        "output_path": stage,
    }
    async with launch_input_data_agent("resolve") as agent:
        result = await agent.resolve_input_data(archived)
        latest = await agent.resolve_input_data(recent)

    assert [cycle["cycle"] for cycle in result["cycles"]] == [
        "2021030100",
        "2024060112",
    ]
    assert result["complete"] is True and result["unavailable"] == []
    assert result["files"] == 6
    for cycle in result["cycles"]:
        assert cycle["skipped"] == {"nomads": "nomads keeps only the last 10 days"}
        for file in cycle["files"]:
            assert file["store"] == "aws"
            # A 1 degree GFS file is tens of megabytes
            assert 10e6 < file["size"] < 100e6
    old = result["cycles"][0]["files"][0]
    assert old["url"].endswith("/gfs.20210301/00/gfs.t00z.pgrb2.1p00.f000")
    assert result["bytes"] == sum(
        file["size"] for cycle in result["cycles"] for file in cycle["files"]
    )

    assert latest["complete"] is True
    (file,) = latest["cycles"][0]["files"]
    assert file["store"] == "nomads" and file["url"].startswith(
        "https://nomads.ncep.noaa.gov/"
    )
    assert (
        file["path"] == f"{stage}/{recent['yyyymmddhh']}/ics/gfs.t12z.pgrb2.1p00.f000"
    )
