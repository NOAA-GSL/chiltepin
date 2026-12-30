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
    ("physics", "config_physics_suite"),
)

# The physics suites a forecast can run, MPAS's default first. mesoscale_reference
# is for meshes coarser than convection permits, and convection_permitting, with
# the Thompson microphysics UPP assumes for MPAS, is for finer ones and meshes
# refined to them.
PHYSICS_SUITES = ("mesoscale_reference", "convection_permitting")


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


def check_suite(suite: Any) -> str:
    """Return a requested physics suite, checked.

    Parameters
    ----------
    suite : Any
        The suite, one of ``PHYSICS_SUITES``

    Returns
    -------
    str
        The suite

    Raises
    ------
    ValueError
        If it is not one of ``PHYSICS_SUITES``.
    """
    if suite not in PHYSICS_SUITES:
        raise ValueError(
            f"physics_suite must be one of {', '.join(PHYSICS_SUITES)}, got {suite!r}"
        )
    return suite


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


# The tables of the Thompson microphysics, which the model reads when it starts
# and MPAS-Data does not have, so its build_tables program makes them
THOMPSON_TABLES = (
    "MP_THOMPSON_QRacrQG_DATA.DBL",
    "MP_THOMPSON_QRacrQS_DATA.DBL",
    "MP_THOMPSON_freezeH2O_DATA.DBL",
    "MP_THOMPSON_QIautQS_DATA.DBL",
)

# The microphysics of each suite, which config_microp_scheme's default, "suite",
# stands for, and the schemes that read THOMPSON_TABLES
_SUITE_MICROPHYSICS = {
    "mesoscale_reference": "mp_wsm6",
    "convection_permitting": "mp_thompson",
}
_THOMPSON = ("mp_thompson", "mp_thompson_aerosols")


def microphysics(namelist: dict[str, Any]) -> str:
    """Return the microphysics scheme a forecast runs.

    Parameters
    ----------
    namelist : dict
        The forecast's namelist options, with its ``config_physics_suite``

    Returns
    -------
    str
        ``config_microp_scheme``, or the suite's scheme if it is ``"suite"``, or
        an empty string if the suite is not one the agent knows. A namelist
        without a suite, as forecasts made before the agent set it have, runs
        MPAS's default namelist's, ``mesoscale_reference``.
    """
    physics = namelist.get("physics", {})
    scheme = physics.get("config_microp_scheme", "suite")
    if scheme == "suite":
        suite = physics.get("config_physics_suite", PHYSICS_SUITES[0])
        scheme = _SUITE_MICROPHYSICS.get(suite, "")
    return str(scheme)


def uses_thompson(namelist: dict[str, Any]) -> bool:
    """Return whether a forecast's microphysics is Thompson's, which reads its tables.

    Parameters
    ----------
    namelist : dict
        The forecast's namelist options, with its ``config_physics_suite``

    Returns
    -------
    bool
        Whether ``microphysics()`` is a Thompson scheme
    """
    return microphysics(namelist) in _THOMPSON


def has_thompson_tables(share: str) -> bool:
    """Return whether an install's share directory has the Thompson tables.

    Parameters
    ----------
    share : str
        The install's ``share/MPAS/core_atmosphere``

    Returns
    -------
    bool
        Whether each of ``THOMPSON_TABLES`` is there and not empty
    """
    return all(
        os.path.isfile(path) and os.path.getsize(path) > 0
        for path in (os.path.join(share, name) for name in THOMPSON_TABLES)
    )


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


def stream_variables(share: str, registry: _variables.Registry) -> list[str]:
    """Return the variables to tell the history stream to write besides its list.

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
    list of str
        The variables
    """
    already: set[str] = set()
    for name in _variables.STREAM_LISTS.values():
        already |= _variables.written(os.path.join(share, name), registry)
    return _variables.to_write(registry, already)


def requested_variables() -> list[str]:
    """Return the variables the profile asks the history stream to write.

    These are before the install's Registry and stream lists are read, so they
    are what a run's record keeps, and a run made with others is not reused.

    Returns
    -------
    list of str
        The variables
    """
    return _variables.requested()


def streams(
    init: str,
    history_hours: int,
    diagnostics_hours: int,
    lbc_hours: int | None,
    orography: str | None,
    non_stationary: str | None,
    extra: list[str] | None = None,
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
    extra : list of str, optional
        The variables for the history stream to write besides its default list,
        as ``stream_variables()`` returns them, by default none

    Returns
    -------
    dict
        The streams, as uwtools' MPAS driver takes them
    """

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
    if extra:
        history["vars"] = list(extra)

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
