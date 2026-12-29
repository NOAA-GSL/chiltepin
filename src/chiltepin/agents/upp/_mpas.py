# SPDX-License-Identifier: Apache-2.0
"""What UPP needs to post an MPAS forecast from MPASSIT's files.

UPP reads MPASSIT's files, in WRF's form, as ``MODELNAME='RAPR'`` and
``SUBMODELNAME='MPAS'``. A field UPP computes from an input its file lacks is
written from zeros, since UPP reads a missing input as zero, with no sign that
anything is missing. And UPP's MPAS reader assumes the Thompson microphysics
for every forecast. So the agent does not use UPP's control file for RRFS's MPAS
forecasts as it is. It leaves out the fields that depend on an input no MPAS
variable supplies, and, for a forecast with the WSM6 microphysics, those that
also depend on the Thompson scheme or the MYNN boundary layer. ``LEFT_OUT`` and
``LEFT_OUT_WSM6`` list them, each with why. These are for the MPAS release, and
its ``mesoscale_reference`` and ``convection_permitting`` suites.
"""

import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from chiltepin.agents.mpas import _forecast
from chiltepin.agents.upp import _control

# UPP's control file for RRFS's MPAS forecasts, in its source's parm, which the
# control files are made from
CONTROL = "mpas/rrfs_mpas_postcntrl.xml"
# The control files, named for the microphysics they are for
SUITES = ("thompson", "wsm6")

# Fields left out for both suites, by the file UPP writes them to, then the
# field's name in the control file, with why. Each was found by running UPP on
# the field with its inputs that MPAS does not supply set to markers, in dry,
# rainy, snowy and ocean cases, and finding the markers in its output.
LEFT_OUT: dict[str, dict[str, str]] = {
    "POSTNAT": {
        "NCGRAUP_ON_HYBRID_LVL": (
            "Needs the graupel number, which neither suite predicts"
        ),
        "NCIFA_ON_HYBRID_LVL": (
            "Needs the ice-friendly aerosol number, which neither suite predicts"
        ),
        "NCWFA_ON_HYBRID_LVL": (
            "Needs the water-friendly aerosol number, which neither suite predicts"
        ),
        "NCCD_ON_HYBRID_LVL": (
            "Needs the cloud droplet number, which neither suite predicts"
        ),
        "SMOKE_ON_HYBRID_LVL": ("Needs smoke, which neither suite has"),
    },
    "POSTPRS": {
        "NCIFA_ON_ISOBARIC_SFC": (
            "Needs the ice-friendly aerosol number, which neither suite predicts"
        ),
        "NCWFA_ON_ISOBARIC_SFC": (
            "Needs the water-friendly aerosol number, which neither suite predicts"
        ),
    },
    "POSTTWO": {
        "ACM_FRAIN_ON_SURFACE": (
            "Needs GSL MPAS's freezing rain accumulation, which the MPAS release does "
            "not have"
        ),
        "AOD_ON_ENTIRE_ATMOS_SINGLE_LYR": (
            "Needs aerosol optical depth, which neither suite has"
        ),
        "AOD_ON_SURFACE": ("Needs aerosol optical depth, which neither suite has"),
        "AVE_DZDT_ON_SIGMA_LVL_0.5-0.8": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "BIOMASS_BURNING_EMISSIONS": ("Needs smoke emissions, which neither suite has"),
        "BUCKET_APCP_ON_SURFACE": (
            "Needs GSL MPAS's precipitation buckets, which the MPAS release does not "
            "have"
        ),
        "BUCKET_GRAUPEL_ON_SURFACE": (
            "Needs GSL MPAS's graupel bucket, which the MPAS release does not have"
        ),
        "BUCKET_WEASD_ON_SURFACE": (
            "Needs GSL MPAS's snow bucket, which the MPAS release does not have"
        ),
        "GSD_ACM_SNOD_ON_SURFACE": (
            "Needs GSL MPAS's snowfall accumulation, which the MPAS release does not "
            "have"
        ),
        "GSD_CFRZR_ON_SURFACE": (
            "Needs GSL MPAS's precipitation buckets, which the MPAS release does not "
            "have"
        ),
        "GSD_CICEP_ON_SURFACE": (
            "Needs GSL MPAS's precipitation buckets, which the MPAS release does not "
            "have"
        ),
        "GSD_CSNOW_ON_SURFACE": (
            "Needs GSL MPAS's precipitation buckets, which the MPAS release does not "
            "have"
        ),
        "GSD_INST_CRAIN_ON_SURFACE": (
            "Needs GSL MPAS's precipitation buckets, which the MPAS release does not "
            "have"
        ),
        "GSD_MAX_LTG_THREAT1_ON_ENTIRE_ATMOS": (
            "Not in UPP's table of the fields it can write, post_avblflds.xml"
        ),
        "GSD_MAX_LTG_THREAT2_ON_ENTIRE_ATMOS": (
            "Not in UPP's table of the fields it can write, post_avblflds.xml"
        ),
        "GSD_MAX_LTG_THREAT3_ON_ENTIRE_ATMOS": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MAX_REL_VORT_ON_SPEC_HGT_LVL_ABOVE_GRND_0-1km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MAX_REL_VORT_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MAX_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MAX_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-3km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-2km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_0-3km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_MIN_UPHL_ON_SPEC_HGT_LVL_ABOVE_GRND_2-5km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "GSD_REFL_ON_SPEC_HGT_LVL_ABOVE_GRND_4km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "HWP_ON_SURFACE": (
            "Needs the hourly wildfire potential, which neither suite has"
        ),
        "MAXVIG_ON_ENTIRE_ATMOS_SINGLE_LYR": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_GRAUPEL_HAIL_DIAMETER_AT_LOWEST_LVL": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_GRAUPEL_HAIL_DIAMETER_IN_COLUMN": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_PRATE_10MIN_ON_SURFACE": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_PRATE_1MIN_ON_SURFACE": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_PRATE_5MIN_ON_SURFACE": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_PRATE_ON_SURFACE": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_REFC_ON_ENTIRE_ATMOS": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_REF_ON_ISOTHERMAL_-10C": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_REF_ON_SPEC_HGT_LVL_ABOVE_GRND_1km": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_UGD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_VGD_ON_SPEC_HGT_LVL_ABOVE_GRND_10m": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MAX_WIND_ON_SPEC_HGT_LVL_ABOVE_GRND_10m": (
            "Needs GSL MPAS's hourly maximum and minimum diagnostics, which the MPAS "
            "release does not have"
        ),
        "MEAN_FIRE_RDIATV_PWR": ("Needs fire radiative power, which neither suite has"),
        "SMOKE_ON_ENTIRE_ATMOS_SINGLE_LYR": ("Needs smoke, which neither suite has"),
        "SMOKE_ON_SPEC_HGT_LVL_ABOVE_GRND_8m": ("Needs smoke, which neither suite has"),
        "TCOLI_ON_ENTIRE_ATMOS": (
            "Needs the column ice water, which the MPAS release does not write"
        ),
        "TCOLW_ON_ENTIRE_ATMOS": (
            "Needs the column liquid water, which the MPAS release does not write"
        ),
    },
}
# Fields also left out for a forecast with the WSM6 microphysics, which runs the
# YSU boundary layer, not MYNN
LEFT_OUT_WSM6: dict[str, dict[str, str]] = {
    "POSTNAT": {
        "MIXL_ON_HYBRID_LVL": (
            "Needs the mixing length of the MYNN boundary layer, which the suite "
            "does not run"
        ),
        "FRACCC_ON_HYBRID_LVL": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "NCIP_ON_HYBRID_LVL": ("Needs the ice number, which WSM6 does not predict"),
        "NCRAIN_ON_HYBRID_LVL": ("Needs the rain number, which WSM6 does not predict"),
        "TKE_ON_HYBRID_LVL": (
            "Needs the turbulent kinetic energy of the MYNN boundary layer, which the "
            "suite does not run"
        ),
    },
    "POSTTWO": {
        "GSD_EXP_CEILING": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "GSD_EXP_CEILING_2": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "HCDC_ON_HIGH_CLOUD_LYR": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "HGT_ON_CLOUD_BASE": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "HGT_ON_CLOUD_TOP": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "INST_TCDC_ON_ENTIRE_ATMOS": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "LCDC_ON_LOW_CLOUD_LYR": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "MCDC_ON_MID_CLOUD_LYR": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "PRES_ON_CLOUD_BASE": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "PRES_ON_CLOUD_TOP": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
        "TCDC_ON_BOUND_LYR": (
            "Needs the cloud fraction of the MYNN boundary layer, which UPP reads all "
            "MPAS cloud cover from and the suite does not run"
        ),
    },
}


def suite_of(namelist: dict[str, Any]) -> str:
    """Return the control file a forecast's UPP run uses.

    Parameters
    ----------
    namelist : dict
        The forecast's namelist options, from its record

    Returns
    -------
    str
        ``"thompson"``, or ``"wsm6"``

    Raises
    ------
    ValueError
        If the forecast's microphysics is neither, so no control file has been
        checked for it.
    """
    scheme = _forecast.microphysics(namelist)
    if scheme in ("mp_thompson", "mp_thompson_aerosols"):
        return "thompson"
    if scheme == "mp_wsm6":
        return "wsm6"
    named = repr(scheme) if scheme else "an unknown scheme"
    raise ValueError(
        "UPP's fields are checked only for forecasts with the WSM6 or the "
        f"Thompson microphysics, not {named}"
    )


def left_out(suite: str) -> dict[tuple[str, str], str]:
    """Return the fields a suite's control file leaves out, with why.

    Parameters
    ----------
    suite : str
        One of ``SUITES``

    Returns
    -------
    dict
        Each field's file and name, and why it is left out
    """
    named = dict(LEFT_OUT)
    if suite == "wsm6":
        for dataset, fields_ in LEFT_OUT_WSM6.items():
            named[dataset] = {**named.get(dataset, {}), **fields_}
    return {
        (dataset, name): why
        for dataset, fields_ in named.items()
        for name, why in fields_.items()
    }


def digest(suite: str) -> str:
    """Return a short digest of the fields a suite's control file leaves out.

    A run's record keeps it, so a run made with other fields is not reused.

    Parameters
    ----------
    suite : str
        One of ``SUITES``

    Returns
    -------
    str
        The MD5 of the fields' files and names
    """
    names = "\n".join(f"{dataset} {name}" for dataset, name in sorted(left_out(suite)))
    return hashlib.md5(names.encode(), usedforsecurity=False).hexdigest()


def control_xml(xml: str, suite: str) -> str:
    """Return UPP's control file without the fields a suite leaves out.

    Parameters
    ----------
    xml : str
        UPP's control file
    suite : str
        One of ``SUITES``

    Returns
    -------
    str
        The control file, as ``_control.without()`` returns it

    Raises
    ------
    ValueError
        If a field to leave out is not in the control file.
    """
    return _control.without(xml, set(left_out(suite)))


def make_controls(share: Path) -> dict[str, str]:
    """Make an install's control files, in ``share/control``, one for each suite.

    Parameters
    ----------
    share : Path
        The install's ``share``, which has UPP's ``parm``

    Returns
    -------
    dict
        The MD5 of each control file, by suite

    Raises
    ------
    ValueError
        If UPP's files are not as the lists of fields to leave out expect.
    RuntimeError
        If the preprocessor makes no file.
    """
    parm = share / "parm"
    xml = (parm / CONTROL).read_text()
    available = _control.table_info((parm / _control.AVAILABLE).read_text())
    target = share / "control"
    target.mkdir(parents=True, exist_ok=True)
    made = {}
    for suite in SUITES:
        with tempfile.TemporaryDirectory(dir=share) as work:
            flat = _control.flat_file(
                parm, control_xml(xml, suite), available, Path(work)
            )
            shutil.copy(flat, target / f"{suite}.txt")
        made[suite] = _control.md5(target / f"{suite}.txt")
    return made


def stamp(path: str) -> str:
    """Return the time an MPASSIT file is named for.

    Parameters
    ----------
    path : str
        The file, such as ``mpassit.2024-06-01_18.00.00.nc``

    Returns
    -------
    str
        The time, as in the name, such as ``2024-06-01_18.00.00``

    Raises
    ------
    ValueError
        If the name is not ``mpassit.<time>.nc``.
    """
    name = os.path.basename(path)
    if not (name.startswith("mpassit.") and name.endswith(".nc")):
        raise ValueError(f"{path} is not named mpassit.<time>.nc")
    return name[len("mpassit.") : -len(".nc")]


def config_of(
    control: str,
    executable: str,
    rundir: str,
    links: dict[str, str],
    name: str,
    valid: str,
) -> dict[str, Any]:
    """Return uwtools' UPP configuration for one time of a run.

    Parameters
    ----------
    control : str
        The control file to use, which uwtools copies to ``postxconfig-NT.txt``
    executable : str
        UPP
    rundir : str
        The directory to run it in
    links : dict
        The files to link in the run directory, by their names there: UPP's
        table and lookup files, and MPASSIT's file
    name : str
        MPASSIT's file, as it is named in ``links``
    valid : str
        The time, as ``YYYY-MM-DDTHH:MM:SSZ``

    Returns
    -------
    dict
        The configuration
    """
    when = valid.rstrip("Z").replace("T", "_")
    return {
        "upp": {
            "control_file": control,
            "execution": {
                "executable": executable,
                "mpicmd": "$PARSL_MPI_PREFIX",
                # UPP is built with OpenMP. One thread a rank, so a run takes
                # the cores its ranks were given, not every core of the node
                "envcmds": ["export OMP_NUM_THREADS=1"],
            },
            "files_to_link": links,
            "namelist": {
                "update_values": {
                    "model_inputs": {
                        "filename": name,
                        "filenameflux": name,
                        "ioform": "netcdfpara",
                        "grib": "grib2",
                        "datestr": when,
                        "modelname": "RAPR",
                        "submodelname": "MPAS",
                        "filenameflat": _control.FLAT,
                    }
                }
            },
            "rundir": rundir,
        }
    }
