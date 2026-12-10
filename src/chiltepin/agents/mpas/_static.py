# SPDX-License-Identifier: Apache-2.0
"""Helpers for making a mesh's static fields with MPAS's init_atmosphere."""

import copy
from typing import Any, Dict, List


def merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """Return ``base`` with each group's options replaced by ``overrides``'."""
    merged = copy.deepcopy(base)
    for group, options in overrides.items():
        merged.setdefault(group, {}).update(copy.deepcopy(options))
    return merged


def option(namelist: Dict[str, Any], group: str, name: str, default: Any) -> Any:
    """Return an option's value in a namelist, or its MPAS default."""
    return namelist.get(group, {}).get(name, default)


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
    return needed


def config_of(
    namelist: Dict[str, Any], executable: str, grid: str, static: str
) -> Dict[str, Any]:
    """Return uwtools' mpas_init configuration for the static step.

    The run directory and the boundary conditions' placeholder, which the
    driver requires, are set where the run is made.
    """
    return {
        "mpas_init": {
            "execution": {"executable": executable, "mpicmd": "$PARSL_MPI_PREFIX"},
            "namelist": {"update_values": namelist},
            "streams": {
                "input": {
                    "filename_template": grid,
                    "input_interval": "initial_only",
                    "mutable": False,
                    "type": "input",
                },
                "output": {
                    "filename_template": static,
                    "output_interval": "initial_only",
                    "mutable": False,
                    "type": "output",
                    "clobber_mode": "overwrite",
                    # CDF-5, which the model reads
                    "io_type": "pnetcdf,cdf5",
                },
            },
        }
    }


def tail(path: str, limit: int = 2000) -> str:
    """Return the end of a log, or nothing if there is none to read."""
    try:
        with open(path, errors="replace") as stream:
            return stream.read()[-limit:]
    except OSError:
        return ""
