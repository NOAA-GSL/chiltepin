# SPDX-License-Identifier: Apache-2.0
"""The variables a forecast writes for MPASSIT to interpolate and UPP to read.

MPASSIT's own variable lists are short. UPP's MPAS reader, ``INITPOST_MPAS``,
reads many more fields from MPASSIT's files, such as the surface fluxes, the
roughness and friction velocity, and the radiation and precipitation
diagnostics, and fills the ones it does not find with a missing value. Each row
here names one of them: the MPASSIT list it goes in, the MPAS variable that
MPASSIT reads it from, the WRF name it is written as and UPP reads it by, and
whether MPAS's default streams write it. The MPAS variables are those of the
MPAS 8.4.2 Registry. A variable whose physics is not in use is skipped by MPAS
when it writes, and by MPASSIT's lists when the file lacks it, so a row does not
need the physics it comes from.

It imports only the standard library.
"""

# The history and diagnostics files MPASSIT reads, and the lists it reads from each
FILES = {
    "histlist_2d": "history",
    "histlist_3d": "history",
    "histlist_soil": "history",
    "diaglist": "diagnostics",
}

# (MPASSIT list, MPAS variable, WRF name, written by MPAS's default streams)
VARIABLES = (
    # Precipitation, reflectivity and radiation diagnostics
    ("diaglist", "rainncv", "RAINNCV", False),
    ("diaglist", "snowncv", "SNOWNCV", False),
    ("diaglist", "graupelncv", "GRAUPELNCV", False),
    ("diaglist", "refl10cm", "REFL_10CM", False),
    ("diaglist", "swdnb", "SWDOWN", False),
    ("diaglist", "swddni", "SWDDNI", False),
    ("diaglist", "swddif", "SWDDIF", False),
    ("diaglist", "swupt", "SWUPT", False),
    ("diaglist", "olrtoa", "OLR", True),
    # Surface and boundary layer fields
    ("histlist_2d", "hfx", "HFX", True),
    ("histlist_2d", "lh", "LH", True),
    ("histlist_2d", "hpbl", "PBLH", True),
    ("histlist_2d", "vegfra", "VEGFRA", True),
    ("histlist_2d", "rmol", "RMOL", False),
    ("histlist_2d", "znt", "ZNT", False),
    ("histlist_2d", "ust", "UST", False),
    ("histlist_2d", "mavail", "MAVAIL", False),
    # Land surface fields, two of which are categories, which MPASSIT takes from
    # the nearest cell
    ("histlist_2d", "ivgtyp", "IVGTYP", False),
    ("histlist_2d", "isltyp", "ISLTYP", False),
    ("histlist_2d", "shdmin", "SHDMIN", False),
    ("histlist_2d", "shdmax", "SHDMAX", False),
    ("histlist_2d", "canwat", "CANWAT", False),
    ("histlist_2d", "snowc", "SNOWC", False),
    ("histlist_2d", "sfcrunoff", "SFROFF", False),
    # Accumulated precipitation by kind, of the microphysics in use
    ("histlist_2d", "snownc", "ACSNOW", False),
    ("histlist_2d", "graupelnc", "ACGRAUP", False),
    # Number concentrations, which the Thompson microphysics writes in its scalars,
    # and boundary layer fields, which the MYNN scheme has
    ("histlist_3d", "nc", "QNCLOUD", True),
    ("histlist_3d", "nwfa", "QNWFA", True),
    ("histlist_3d", "nifa", "QNIFA", True),
    ("histlist_3d", "cldfrac_bl", "CLDFRA_BL", False),
    ("histlist_3d", "qke", "QKE", False),
    ("histlist_3d", "el_pbl", "EL_PBL", False),
)


def written(file: str) -> tuple[str, ...]:
    """Return the MPAS variables a stream must be told to write.

    Parameters
    ----------
    file : str
        ``"history"`` or ``"diagnostics"``

    Returns
    -------
    tuple of str
        The variables of that file's lists that MPAS's default stream does not
        write, in the order of the table
    """
    return tuple(
        mpas
        for name, mpas, _, default in VARIABLES
        if FILES[name] == file and not default
    )


def entries(name: str) -> list[tuple[str, str]]:
    """Return the variables to add to one of MPASSIT's lists.

    Parameters
    ----------
    name : str
        The list, such as ``"histlist_2d"``

    Returns
    -------
    list of tuple
        Each variable's MPAS name and WRF name
    """
    return [(mpas, wrf) for each, mpas, wrf, _ in VARIABLES if each == name]
