# SPDX-License-Identifier: Apache-2.0
"""Real requests for input data, resolved by a launched input data agent.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to NOAA's data on Amazon Web Services and to
NCEP's NOMADS server. Only HEAD requests are sent, so nothing is downloaded.
"""

import datetime as dt

import pytest

# The hours from 2021030100 to 2024060112, so the range has just those two
ONE_STEP = (
    int((dt.datetime(2024, 6, 1, 12) - dt.datetime(2021, 3, 1)).total_seconds()) // 3600
)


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


@pytest.mark.asyncio
async def test_real_hrrr_and_rap_requests_are_resolved(
    mesh_test_directory, launch_input_data_agent
):
    stage = str(mesh_test_directory / "stage")
    # A 48 hour HRRR run from a cycle with longer forecasts
    hrrr = {
        "source": "HRRR",
        "yyyymmddhh": "2024060118",
        "ics_or_lbcs": "both",
        "forecast_length": 48,
        "lbc_interval_hours": 24,
        "output_path": stage,
    }
    # A 24 hour RAP run at 12Z, from the 09Z cycle, which goes to hour 51
    rap = {
        "source": "RAP",
        "grid": "awip32",
        "yyyymmddhh": "2024060112",
        "ics_or_lbcs": "both",
        "forecast_length": 24,
        "lbc_interval_hours": 12,
        "time_offset_hours": 3,
        "output_path": stage,
    }
    # Yesterday's HRRR, which NOMADS still has
    yesterday = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=1)
    recent = {
        "source": "HRRR",
        "yyyymmddhh": yesterday.strftime("%Y%m%d") + "06",
        "ics_or_lbcs": "ics",
        "stores": ["nomads"],
        "output_path": stage,
    }
    async with launch_input_data_agent("resolve-rr") as agent:
        results = [await agent.resolve_input_data(r) for r in (hrrr, rap, recent)]

    for result in results:
        assert result["complete"] is True, result["unavailable"]
    found = results[0]["cycles"][0]["files"]
    assert [f["forecast_hour"] for f in found] == [0, 24, 48]
    assert found[-1]["url"].endswith("/hrrr.20240601/conus/hrrr.t18z.wrfprsf48.grib2")
    # A 3 km HRRR file on pressure levels is hundreds of megabytes
    assert all(100e6 < f["size"] < 1e9 for f in found)
    rapped = results[1]["cycles"][0]["files"]
    assert [f["name"] for f in rapped] == [
        "rap.t09z.awip32f03.grib2",
        "rap.t09z.awip32f15.grib2",
        "rap.t09z.awip32f27.grib2",
    ]
    assert all(5e6 < f["size"] < 50e6 for f in rapped)
    (latest,) = results[2]["cycles"][0]["files"]
    assert latest["store"] == "nomads"
