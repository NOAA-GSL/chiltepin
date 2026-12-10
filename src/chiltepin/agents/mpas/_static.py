# SPDX-License-Identifier: Apache-2.0
"""Helpers for making a mesh's static fields with MPAS's init_atmosphere."""

import copy
from typing import Any, Dict, List, Optional


def merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` with each group's options replaced by ``overrides``'."""
    merged = copy.deepcopy(base)
    for group, options in overrides.items():
        merged.setdefault(group, {}).update(copy.deepcopy(options))
    return merged


def option(namelist: Dict[str, Any], group: str, name: str, default: Any) -> Any:
    """Return an option's value in a namelist, or its MPAS default."""
    return namelist.get(group, {}).get(name, default)


def writes_ugwp(namelist: Dict[str, Any]) -> bool:
    """Return whether the options make the separate ``ugwp_oro_data`` file."""
    return bool(
        option(namelist, "preproc_stages", "config_native_gwd_gsl_static", False)
    )


def optional_datasets(namelist: Dict[str, Any]) -> List[str]:
    """Return the optional GEOG datasets a namelist's options read."""
    needed = []
    if (
        option(namelist, "data_sources", "config_landuse_data", None)
        == "MODIFIED_IGBP_MODIS_NOAH_15s"
    ):
        needed.append("modis_landuse_20class_15s")
    if option(namelist, "data_sources", "config_soilcat_data", None) == "BNU":
        needed.append("bnu_soiltype_top")
    if writes_ugwp(namelist):
        needed.append("topo_ugwp")
    return needed


def stream(path: str) -> Dict[str, Any]:
    """Return an output stream of init_atmosphere that writes one file once."""
    return {
        "filename_template": path,
        "output_interval": "initial_only",
        "mutable": False,
        "type": "output",
        "clobber_mode": "overwrite",
        # CDF-5, which the model reads
        "io_type": "pnetcdf,cdf5",
    }


def config_of(
    namelist: Dict[str, Any],
    executable: str,
    grid: str,
    static: str,
    ugwp: Optional[str],
) -> Dict[str, Any]:
    """Return uwtools' mpas_init configuration for the static step.

    The output streams name the files the step makes. The run directory and
    the boundary conditions' placeholder, which the driver requires, are set
    where the run is made, as are the files' temporary names.
    """
    streams = {
        "input": {
            "filename_template": grid,
            "input_interval": "initial_only",
            "mutable": False,
            "type": "input",
        },
        "output": stream(static),
    }
    if ugwp is not None:
        streams["ugwp_oro_data"] = stream(ugwp)
    return {
        "mpas_init": {
            "execution": {"executable": executable, "mpicmd": "$PARSL_MPI_PREFIX"},
            "namelist": {"update_values": namelist},
            "streams": streams,
        }
    }


def tail(path: str, limit: int = 2000) -> str:
    """Return the end of a log, or nothing if there is none to read."""
    try:
        with open(path, errors="replace") as stream:
            return stream.read()[-limit:]
    except OSError:
        return ""
