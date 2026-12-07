# SPDX-License-Identifier: Apache-2.0
"""Making a run of ungrib from an input data manifest, and checking what it made.

The input data agent's ``input_data.json`` lists a run's GRIB files, with their
valid times. ungrib reads them all, from the first valid time to the last,
every interval, and writes an intermediate file, ``FILE:YYYY-MM-DD_HH``, for
each time. uwtools' ungrib driver runs it, from the configuration
``config_of()`` makes. It imports only the standard library.
"""

import datetime as dt
import json
import os
from typing import Any, Dict, List, Optional

# The Vtable WPS has for each source and grid. Vtable.RAP.pressure.ncep has no
# soil fields, so pressure-level RAP and HRRR files read with it give none.
DEFAULT_VTABLES = {
    ("GFS", "0p25"): "Vtable.GFS",
    ("GFS", "0p50"): "Vtable.GFS",
    ("GFS", "1p00"): "Vtable.GFS",
    ("HRRR", "wrfprs"): "Vtable.RAP.pressure.ncep",
    ("HRRR", "wrfnat"): "Vtable.raphrrr",
    ("RAP", "wrfnat"): "Vtable.raphrrr",
    ("RAP", "awp130pgrb"): "Vtable.RAP.pressure.ncep",
    ("RAP", "awip32"): "Vtable.RAP.pressure.ncep",
}
PREFIX = "FILE"
_VALID = "%Y-%m-%dT%H:%M:%SZ"


def read_input(path: str) -> Dict[str, Any]:
    """Return an input data manifest, checked to have every file staged.

    Returns
    -------
    dict
        The manifest, with ``files`` sorted by valid time, and ``times``, the
        valid times, each once, in order.

    Raises
    ------
    ValueError
        If it cannot be read, is not an input data manifest, has a file that
        was not staged, or two files of one valid time, or its cycle is not
        ``YYYYMMDDHH``.
    """
    try:
        with open(path) as stream:
            manifest = json.load(stream)
    except FileNotFoundError:
        raise ValueError(f"There is no input data manifest at {path}") from None
    except (OSError, ValueError) as e:
        raise ValueError(
            f"The input data manifest {path} cannot be read: {e}"
        ) from None
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files, list) or not files:
        raise ValueError(f"{path} is not an input data manifest: it lists no files")
    if not all(isinstance(entry, dict) for entry in files):
        raise ValueError(f"{path} is not an input data manifest: a file is not one")
    for key in ("source", "grid", "cycle"):
        if not isinstance(manifest.get(key), str):
            raise ValueError(f"{path} is not an input data manifest: it has no {key}")
    try:
        dt.datetime.strptime(manifest["cycle"], "%Y%m%d%H")
    except ValueError:
        raise ValueError(
            f"{path} is not an input data manifest: its cycle, "
            f"{manifest['cycle']!r}, is not YYYYMMDDHH"
        ) from None
    failed = [entry.get("name") for entry in files if entry.get("status") == "failed"]
    if failed or manifest.get("complete") is False:
        raise ValueError(
            f"The input data of {path} is not all staged: "
            f"{', '.join(map(str, failed)) or 'it is incomplete'}. Stage it again "
            "with fetch_input_data first"
        )
    try:
        ordered = sorted(
            files, key=lambda entry: dt.datetime.strptime(entry["valid_time"], _VALID)
        )
        paths = [str(entry["path"]) for entry in ordered]
    except (KeyError, TypeError, ValueError):
        raise ValueError(
            f"{path} is not an input data manifest: a file has no valid_time or path"
        ) from None
    times = [dt.datetime.strptime(entry["valid_time"], _VALID) for entry in ordered]
    if len(set(times)) != len(times):
        raise ValueError(
            f"{path} has two files of one valid time, which ungrib would read as one"
        )
    return {**manifest, "files": ordered, "paths": paths, "times": times}


def interval_hours(times: List[dt.datetime]) -> int:
    """Return the hours between valid times, the same between each two.

    A single time has a step of 1 hour, which ungrib needs but does not use.

    Raises
    ------
    ValueError
        If the times are not evenly spaced in whole hours.
    """
    if len(times) == 1:
        return 1
    steps = {later - earlier for earlier, later in zip(times, times[1:])}
    if len(steps) != 1:
        shown = ", ".join(sorted({str(step) for step in steps}))
        raise ValueError(
            f"ungrib reads files evenly spaced in time, but these are {shown} apart"
        )
    (step,) = steps
    if step.total_seconds() % 3600:
        raise ValueError(f"ungrib reads files whole hours apart, not {step}")
    return int(step.total_seconds() // 3600)


def vtable_copy_name(name: str) -> str:
    """Return the name a Vtable of a request's own is copied into a run as.

    A name starting with ``Vtable.`` is kept, and others get that prefix, so
    the copy cannot be one of the run's other files, such as ``namelist.wps``
    or the ``Vtable`` link ungrib reads, which a bare ``Vtable`` would be.
    """
    if name in ("Vtable", "Vtable."):
        return "Vtable.custom"
    return name if name.startswith("Vtable.") else f"Vtable.{name}"


def vtable_name(source: str, grid: str) -> Optional[str]:
    """Return the WPS Vtable for a source's grid, or None if there is none."""
    return DEFAULT_VTABLES.get((source, grid))


def config_of(
    manifest: Dict[str, Any], run_dir: str, vtable: str, executable: str
) -> Dict[str, Any]:
    """Return uwtools' ungrib configuration for a checked manifest's files."""
    times = manifest["times"]
    return {
        "ungrib": {
            "execution": {"executable": executable},
            "gribfiles": manifest["paths"],
            "rundir": run_dir,
            "start": times[0].strftime("%Y-%m-%dT%H:%M:%S"),
            "stop": times[-1].strftime("%Y-%m-%dT%H:%M:%S"),
            # Whole hours, as uwtools reads a number
            "step": interval_hours(times),
            "vtable": vtable,
        }
    }


def outputs(run_dir: str, times: List[dt.datetime]) -> List[str]:
    """Return the intermediate files ungrib writes for the times, in order."""
    return [
        os.path.join(run_dir, f"{PREFIX}:{time.strftime('%Y-%m-%d_%H')}")
        for time in times
    ]


def tail(path: str, limit: int = 2000) -> str:
    """Return the end of a log, or nothing if there is none to read."""
    try:
        with open(path, errors="replace") as stream:
            return stream.read()[-limit:]
    except OSError:
        return ""
