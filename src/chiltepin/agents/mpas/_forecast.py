# SPDX-License-Identifier: Apache-2.0
"""Helpers for running MPAS-Atmosphere's model, atmosphere, from a run's conditions."""

import datetime as dt
import os
from typing import Any

from chiltepin.agents.mpas import _variables

# The longest time step, in seconds, for each kilometer of the mesh's finest
# spacing, which the MPAS user guide gives as a stable choice
SECONDS_PER_KM = 6
# nominalMinDc is the mesh's finest spacing, a little under its nominal one,
# such as 9,986 m for 10 km, so the limit allows this much more
_TOLERANCE = 1.01


# The files of the install's share/MPAS/core_atmosphere that uwtools writes
# itself, which are not linked into a run
_WRITTEN = ("namelist.atmosphere", "streams.atmosphere")

# The namelist options the agent sets from the request and its inputs
FIXED = (
    ("nhyd_model", "config_dt"),
    ("nhyd_model", "config_start_time"),
    ("nhyd_model", "config_run_duration"),
    ("limited_area", "config_apply_lbcs"),
    ("decomposition", "config_block_decomp_file_prefix"),
)


def mesh_of(init: str) -> dict[str, Any]:
    """Return a run's mesh spacing, in meters, and whether it is regional.

    The spacing is ``nominalMinDc``, which init_atmosphere's static step
    scales to meters, and a mesh is regional if it has boundary cells.

    Raises
    ------
    ValueError
        If the file cannot be read or has no ``nominalMinDc``.
    """
    from netCDF4 import Dataset

    try:
        with Dataset(init) as data:
            spacing = float(data["nominalMinDc"][0])
            regional = "bdyMaskCell" in data.variables and bool(
                data["bdyMaskCell"][:].max() > 0
            )
    except (OSError, IndexError, KeyError) as e:
        raise ValueError(f"The mesh spacing of {init} cannot be read: {e}") from None
    return {"spacing_m": spacing, "regional": regional}


def _limit(spacing_m: float) -> float:
    """Return the longest stable time step at a spacing, in seconds."""
    return SECONDS_PER_KM * spacing_m / 1000 * _TOLERANCE


def safe_step(spacing_m: float) -> int:
    """Return the largest divisor of 3600 s that is a stable time step at a spacing."""
    limit = _limit(spacing_m)
    return max(
        (step for step in range(1, 3601) if 3600 % step == 0 and step <= limit),
        default=1,
    )


def check_step(step: Any, spacing_m: float) -> int:
    """Return a requested time step, checked to be stable and to divide an hour.

    Raises
    ------
    ValueError
        If it is not a whole number of seconds that divides 3600, or is longer
        than the stable step at the mesh's spacing.
    """
    if isinstance(step, bool) or not isinstance(step, int) or step < 1 or 3600 % step:
        raise ValueError(
            f"time_step must be a whole number of seconds that divides 3600, "
            f"got {step!r}"
        )
    limit = _limit(spacing_m)
    if step > limit:
        raise ValueError(
            f"A time step of {step} s is not stable on a mesh whose finest spacing "
            f"is {spacing_m / 1000:.3g} km, which allows at most {limit:.0f} s "
            f"({SECONDS_PER_KM} s per km). {safe_step(spacing_m)} s is the default"
        )
    return step


def output_times(start: dt.datetime, hours: int, interval: int) -> list[dt.datetime]:
    """Return the times a stream writes at every ``interval`` hours, from the start."""
    return [start + dt.timedelta(hours=h) for h in range(0, hours + 1, interval)]


def output_names(prefix: str, times: list[dt.datetime]) -> list[str]:
    """Return the names of the files of a stream, ``<prefix>.YYYY-MM-DD_HH.00.00.nc``."""
    return [f"{prefix}.{time.strftime('%Y-%m-%d_%H')}.00.00.nc" for time in times]


def tables(share: str) -> dict[str, str]:
    """Return the files a run links from the install's ``share/MPAS/core_atmosphere``.

    They are the physics tables, and the lists of the variables of the streams.
    """
    return {
        name: os.path.join(share, name)
        for name in sorted(os.listdir(share))
        if name not in _WRITTEN
    }


def ugwp(namelist: dict[str, Any]) -> dict[str, bool]:
    """Return which of UGWP's input files the namelist's options read.

    ``orography`` is the mesh's ``ugwp_oro_data`` file, which the UGWP
    orographic drag reads, and ``non_stationary`` is ``ugwp_limb_tau.nc``, which
    the non-stationary drag reads.
    """
    physics = namelist.get("physics", {})
    return {
        "orography": physics.get("config_gwdo_scheme") == "bl_ugwp_gwdo",
        "non_stationary": bool(physics.get("config_ngw_scheme", False)),
    }


def stream_variables(share: str, registry: _variables.Registry) -> dict[str, list[str]]:
    """Return the variables to tell each output stream to write besides its list.

    MPASSIT reads the soil layers' depths and the terrain from history files,
    and UPP reads from MPASSIT's files the fields of the profile in
    ``_variables``. Of them, the install's Registry says which MPAS has, and its
    stream lists which the default streams write already.

    Parameters
    ----------
    share : str
        The install's ``share/MPAS/core_atmosphere``, which has its stream lists
    registry : _variables.Registry
        The install's Registry

    Returns
    -------
    dict
        The variables of the ``history`` and ``diagnostics`` streams
    """
    return {
        file: _variables.to_write(
            file,
            registry,
            _variables.written(os.path.join(share, name), registry),
        )
        for file, name in _variables.STREAM_LISTS.items()
    }


def requested_variables() -> dict[str, list[str]]:
    """Return the variables the profile asks each output stream to write.

    These are before the install's Registry and stream lists are read, so they
    are what a run's record keeps, and a run made with others is not reused.

    Returns
    -------
    dict
        The variables of the ``history`` and ``diagnostics`` streams
    """
    return {file: _variables.requested(file) for file in _variables.STREAM_LISTS}


def streams(
    init: str,
    history_hours: int,
    diagnostics_hours: int,
    lbc_hours: int | None,
    orography: str | None,
    non_stationary: str | None,
    extra: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    """Return the streams of a forecast.

    The initial conditions are read from where ``make_ics`` made them, and the
    history and diagnostics files are written in the run directory.

    Parameters
    ----------
    init : str
        The initial conditions, ``init.nc``
    history_hours, diagnostics_hours : int
        The hours between history files and between diagnostics files
    lbc_hours : int or None
        The hours between lateral boundary conditions, or None on a global mesh
    orography : str or None
        The UGWP orographic drag's file, if the physics reads one
    non_stationary : str or None
        The UGWP non-stationary drag's file, if the physics reads one
    extra : dict, optional
        The variables to write besides the default lists, as
        ``stream_variables()`` returns them, by default none

    Returns
    -------
    dict
        The streams, as uwtools' MPAS driver takes them
    """
    extra = extra or {}

    def output(prefix: str, hours: int, files: str) -> dict[str, Any]:
        return {
            "filename_template": f"{prefix}.$Y-$M-$D_$h.$m.$s.nc",
            "output_interval": f"{hours}:00:00",
            "mutable": True,
            "type": "output",
            "clobber_mode": "overwrite",
            "io_type": "pnetcdf,cdf5",
            "files": [files],
        }

    history = output("history", history_hours, "stream_list.atmosphere.output")
    if extra.get("history"):
        history["vars"] = list(extra["history"])

    def read_once(path: str) -> dict[str, Any]:
        return {
            "filename_template": path,
            "input_interval": "initial_only",
            "mutable": False,
            "type": "input",
        }

    diagnostics = output(
        "diag", diagnostics_hours, "stream_list.atmosphere.diagnostics"
    )
    if extra.get("diagnostics"):
        diagnostics["vars"] = list(extra["diagnostics"])
    result = {
        "input": read_once(init),
        "output": history,
        "diagnostics": diagnostics,
    }
    if lbc_hours is not None:
        result["lbc_in"] = {
            "filename_template": "lbc.$Y-$M-$D_$h.$m.$s.nc",
            "filename_interval": "input_interval",
            "input_interval": f"{lbc_hours}:00:00",
            "mutable": False,
            "type": "input",
        }
    if orography is not None:
        result["ugwp_oro_data_in"] = read_once(orography)
    if non_stationary is not None:
        result["ugwp_ngw_in"] = read_once(non_stationary)
    return result
