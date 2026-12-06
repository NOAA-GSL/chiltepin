# SPDX-License-Identifier: Apache-2.0
"""Real GFS files, staged by a launched input data agent.

Runs only with ``--config=<platform config>``. The config's ``service``
resource needs internet access to NOAA's data on Amazon Web Services. It
downloads two 1 degree GFS files, about 90 MB, once: they are kept when asked
for again, and copied from where they are staged by a store on disk.
"""

import hashlib
import json
from pathlib import Path

import pytest

REQUEST = {
    "yyyymmddhh": "2024060112",
    "ics_or_lbcs": "both",
    "forecast_length": 6,
    "lbc_interval_hours": 6,
    "grid": "1p00",
    "stores": ["aws"],
}


@pytest.mark.asyncio
async def test_real_gfs_files_are_staged(mesh_test_directory, launch_input_data_agent):
    stage = mesh_test_directory / "stage"
    copies = mesh_test_directory / "copies"
    request = {**REQUEST, "output_path": str(stage)}
    run = stage / "2024060112"
    # The files where they are staged, as stores on disk for another
    # request, one for each role's directory
    own = {
        **REQUEST,
        "output_path": str(copies),
        "stores": [
            {"name": "ics", "path": str(stage / "{yyyymmddhh}" / "ics")},
            {"name": "lbcs", "path": str(stage / "{yyyymmddhh}" / "lbcs")},
        ],
    }
    async with launch_input_data_agent("fetch") as agent:
        first = await agent.fetch_input_data(request)
        again = await agent.fetch_input_data(request)
        # One file lost, as a cut-off download leaves its part
        lbc = run / "lbcs" / "gfs.t12z.pgrb2.1p00.f006"
        size = lbc.stat().st_size
        with open(lbc, "rb") as stream:
            head = stream.read(size // 2)
        lbc.unlink()
        Path(f"{lbc}.part").write_bytes(head)
        resumed = await agent.fetch_input_data(request)
        copied = await agent.fetch_input_data(own)

    assert first["complete"] is True and first["downloaded"] == 2
    files = first["cycles"][0]["files"]
    assert [file["path"] for file in files] == [
        str(run / "ics" / "gfs.t12z.pgrb2.1p00.f000"),
        str(run / "lbcs" / "gfs.t12z.pgrb2.1p00.f006"),
    ]
    for file in files:
        staged = Path(file["path"])
        body = staged.read_bytes()
        assert body[:4] == b"GRIB" and body[-4:] == b"7777"
        assert len(body) == file["size"] and file["store"] == "aws"
        # AWS gives the MD5, which the download was checked against
        assert file["md5"] == hashlib.md5(body).hexdigest()
        assert not Path(f"{staged}.part").exists()
    assert first["bytes_staged"] == sum(file["size"] for file in files)

    manifest = json.loads((run / "input_data.json").read_text())
    assert first["cycles"][0]["manifest"] == str(run / "input_data.json")
    assert manifest["complete"] is True and manifest["grid"] == "1p00"
    # As the last request staging the run wrote it, which resumed the LBC
    assert [entry["status"] for entry in manifest["files"]] == ["reused", "downloaded"]
    assert [entry["md5"] for entry in manifest["files"]] == [
        file["md5"] for file in files
    ]

    # Asked for again, both are kept
    assert (again["downloaded"], again["reused"], again["bytes_staged"]) == (0, 2, 0)
    # The cut-off file is resumed from its half
    assert resumed["downloaded"] == 1 and resumed["reused"] == 1
    assert resumed["bytes_staged"] == size - len(head)
    assert lbc.stat().st_size == size

    # Copied from where they are staged, by a store on disk. Each file is
    # found in the first store that has it, so the ICs in "ics" and the LBCs
    # in "lbcs".
    assert copied["complete"] is True and copied["copied"] == 2
    assert [file["store"] for file in copied["cycles"][0]["files"]] == ["ics", "lbcs"]
    for file in copied["cycles"][0]["files"]:
        assert Path(file["path"]).read_bytes() == Path(file["source_path"]).read_bytes()
        assert not Path(file["path"]).is_symlink()
