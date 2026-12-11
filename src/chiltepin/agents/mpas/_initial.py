# SPDX-License-Identifier: Apache-2.0
"""Helpers for making initial and lateral boundary conditions with init_atmosphere.

The input is the WPS ungrib intermediate files of a run, as the WPS agent's
``ungrib.json`` lists them.
"""

import datetime as dt
import json
import os
from typing import Any, Dict, List

from chiltepin.agents.mpas._static import md5

# The data sources that init_atmosphere has been checked to read. Their
# intermediate files have the land/sea mask and the soil fields it needs.
SOURCES = ("GFS",)

_VALID = "%Y-%m-%dT%H:%M:%SZ"

# The namelist options each step sets from its inputs, which a request cannot set
INIT_FIXED = (
    ("nhyd_model", "config_init_case"),
    ("data_sources", "config_met_prefix"),
    ("decomposition", "config_block_decomp_file_prefix"),
)
LBC_FIXED = INIT_FIXED + (
    ("data_sources", "config_fg_interval"),
    ("dimensions", "config_nvertlevels"),
)


def read_ungrib(path: str) -> Dict[str, Any]:
    """Return what a run of ungrib made, checked to be there and fit for init_atmosphere.

    Returns
    -------
    dict
        The ``path`` and its ``md5``, the ``directory`` of the intermediate
        files, their ``times``, ``paths``, and the ``step_hours`` between them.

    Raises
    ------
    ValueError
        If the record cannot be read, is not one of the WPS agent's, is of data
        init_atmosphere has not been checked to read, or lists intermediate
        files that are not there, or not named ``FILE:YYYY-MM-DD_HH`` in one
        directory.
    """
    try:
        with open(path) as stream:
            record = json.load(stream)
    except FileNotFoundError:
        raise ValueError(f"There is no ungrib record at {path}") from None
    except (OSError, ValueError) as e:
        raise ValueError(f"The ungrib record {path} cannot be read: {e}") from None
    try:
        outputs = record["outputs"]
        step_hours = record["step_hours"]
        paths = [str(output["path"]) for output in outputs]
        times = [dt.datetime.strptime(o["valid_time"], _VALID) for o in outputs]
        manifest = str(record["input_data"])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path} is not a record of the WPS agent's ungrib") from None
    if not paths or isinstance(step_hours, bool) or not isinstance(step_hours, int):
        raise ValueError(f"{path} is not a record of the WPS agent's ungrib")
    try:
        with open(manifest) as stream:
            source = json.load(stream)["source"]
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError(
            f"The input data manifest {manifest}, which {path} read, cannot be read"
        ) from None
    if source not in SOURCES:
        raise ValueError(
            f"Making initial conditions is supported for {', '.join(SOURCES)} data "
            f"only, not {source}. MPAS cannot read the intermediate files of the "
            "other sources the WPS agent has Vtables for, as the documentation says"
        )
    directories = {os.path.dirname(name) for name in paths}
    expected = [f"FILE:{time.strftime('%Y-%m-%d_%H')}" for time in times]
    if len(directories) != 1 or [os.path.basename(n) for n in paths] != expected:
        raise ValueError(
            f"The intermediate files {path} lists are not named FILE:YYYY-MM-DD_HH "
            "in one directory"
        )
    missing = [name for name in paths if not os.path.isfile(name)]
    if missing:
        raise ValueError(
            f"{len(missing)} of the intermediate files {path} lists are not there, "
            f"such as {missing[0]}. Run ungrib again"
        )
    return {
        "path": path,
        "md5": md5(path),
        "directory": directories.pop(),
        "times": times,
        "paths": paths,
        "step_hours": step_hours,
    }


def ics_namelist(graph: str) -> Dict[str, Any]:
    """Return the namelist options of the initial conditions step, for GFS data."""
    return {
        "nhyd_model": {"config_init_case": 7},
        "dimensions": {
            "config_nvertlevels": 55,
            "config_nfglevels": 38,
            "config_nfgsoillevels": 4,
        },
        "data_sources": {"config_met_prefix": "FILE"},
        "preproc_stages": {
            "config_static_interp": False,
            "config_native_gwd_static": False,
            "config_vertical_grid": True,
            "config_met_interp": True,
            "config_input_sst": False,
            "config_frac_seaice": True,
        },
        "decomposition": {"config_block_decomp_file_prefix": f"{graph}.part."},
    }


def lbcs_namelist(ics: Dict[str, Any], graph: str, step_hours: int) -> Dict[str, Any]:
    """Return the namelist options of the boundary conditions step.

    They read the first-guess data as the initial conditions did, and have
    their vertical levels. init_atmosphere's boundary case reads these groups,
    and takes the vertical grid itself from the initial conditions.
    """
    namelist = {
        group: dict(ics[group])
        for group in (
            "nhyd_model",
            "dimensions",
            "data_sources",
            "interpolation_control",
        )
        if group in ics
    }
    namelist.setdefault("nhyd_model", {})["config_init_case"] = 9
    namelist["data_sources"]["config_fg_interval"] = step_hours * 3600
    namelist["decomposition"] = {"config_block_decomp_file_prefix": f"{graph}.part."}
    return namelist


def boundary(ungrib: Dict[str, Any], length_hours: int) -> Dict[str, Any]:
    """Return uwtools' boundary conditions, which link the intermediate files."""
    return {
        "interval_hours": ungrib["step_hours"],
        "length": length_hours,
        # The intermediate files are named by valid time, from the run's start,
        # whatever offset the input data agent fetched them with, so there is
        # no offset between them and the run
        "offset": 0,
        "path": ungrib["directory"],
    }


def ics_streams(static: str) -> Dict[str, Any]:
    """Return the streams of the initial conditions step: the static file in, init.nc out."""
    return {
        "input": {
            "filename_template": static,
            "input_interval": "initial_only",
            "mutable": False,
            "type": "input",
        },
        "output": {
            # Relative, so it is in the run directory, wherever that is moved to
            "filename_template": "init.nc",
            "output_interval": "initial_only",
            "mutable": False,
            "type": "output",
            "clobber_mode": "overwrite",
            "io_type": "pnetcdf,cdf5",
        },
    }


def lbcs_streams(init: str, step_hours: int) -> Dict[str, Any]:
    """Return the streams of the boundary conditions step: init.nc in, a file per time out."""
    return {
        "input": {
            "filename_template": init,
            "input_interval": "initial_only",
            "mutable": False,
            "type": "input",
        },
        "lbc": {
            "filename_template": "lbc.$Y-$M-$D_$h.$m.$s.nc",
            "filename_interval": "output_interval",
            "output_interval": f"{step_hours}:00:00",
            "mutable": False,
            "type": "output",
            "clobber_mode": "overwrite",
            "io_type": "pnetcdf,cdf5",
        },
    }


def lbc_names(times: List[dt.datetime]) -> List[str]:
    """Return the names of the boundary conditions files, one for each time."""
    return [f"lbc.{time.strftime('%Y-%m-%d_%H')}.00.00.nc" for time in times]
