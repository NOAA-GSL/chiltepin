# SPDX-License-Identifier: Apache-2.0
"""The variables a forecast writes for MPASSIT to interpolate and UPP to read.

MPASSIT's own variable lists are short. UPP's MPAS reader, ``INITPOST_MPAS``,
reads many more fields from MPASSIT's files, such as the surface fluxes, the
roughness and friction velocity, and the radiation and precipitation
diagnostics, and fills the ones it does not find with a missing value.

What is known only by people is which MPAS variable is the one UPP means by a
WRF name: ``ACSNOW`` could be MPAS's ``acsnow``, the land surface's snow
accumulation, or ``snownc``, the microphysics' snowfall, and neither the MPAS
Registry nor UPP's source says which. A *profile* holds only those decisions, as
a mapping of the WRF name UPP reads to the MPAS variable, and which one a use of
MPAS needs, such as RRFS's, may differ. Everything else is found from what is
installed: the MPAS Registry says which variables a version has and whether
MPASSIT can interpolate them, so a profile can name variables a version lacks,
such as those only a fork has, and they are left out, and its stream lists say
which its default streams write already. The forecast writes the others in its
history files, and MPASSIT's lists get each variable, its own or the profile's,
in the list of the file that has it, by its dimensions there.

Only the standard library is imported.
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

# Where an install keeps the Registry of its atmosphere core, which lists every
# variable this MPAS has and the physics packages that turn them on, from its prefix
REGISTRY = "share/MPAS/atmosphere.Registry.xml"

# The history and diagnostics files MPASSIT reads, and the lists it reads from each
FILES = {
    "histlist_2d": "history",
    "histlist_3d": "history",
    "histlist_soil": "history",
    "diaglist": "diagnostics",
}

# The stream list file of each, in the install's share/MPAS/core_atmosphere, which
# names the variables the default stream writes
STREAM_LISTS = {
    "history": "stream_list.atmosphere.output",
    "diagnostics": "stream_list.atmosphere.diagnostics",
}

# The variables MPASSIT reads itself from history files, whatever the profile: the
# soil layers' depths, and the terrain
BASE = ("zs", "dzs", "ter")

# A profile maps the WRF name UPP reads to the MPAS variable that is that field.
# The release one is for MPAS as it is released, and names what UPP reads that a
# release has. Most rows are mapped as RRFS2's MPASSIT lists map them. The last
# ones, marked, are not in RRFS2's lists.
RELEASE = {
    # Precipitation, reflectivity and radiation diagnostics
    "RAINNCV": "rainncv",
    "SNOWNCV": "snowncv",
    "GRAUPELNCV": "graupelncv",
    "REFL_10CM": "refl10cm",
    "SWDOWN": "swdnb",
    "SWDDNI": "swddni",
    "SWDDIF": "swddif",
    "SWUPT": "swupt",
    "OLR": "olrtoa",
    # Surface and boundary layer fields
    "HFX": "hfx",
    "LH": "lh",
    "PBLH": "hpbl",
    "VEGFRA": "vegfra",
    "RMOL": "rmol",
    "ZNT": "znt",
    "UST": "ust",
    "MAVAIL": "mavail",
    # Land surface fields, two of which are categories, which MPASSIT takes from
    # the nearest cell
    "IVGTYP": "ivgtyp",
    "ISLTYP": "isltyp",
    "SHDMIN": "shdmin",
    "SHDMAX": "shdmax",
    "CANWAT": "canwat",
    "SNOWC": "snowc",
    "SFROFF": "sfcrunoff",
    # Accumulated precipitation by kind, of the microphysics in use
    "ACSNOW": "snownc",
    "ACGRAUP": "graupelnc",
    # Number concentrations, which the Thompson microphysics writes in its scalars,
    # and boundary layer fields, which the MYNN scheme has
    "QNCLOUD": "nc",
    "QNWFA": "nwfa",
    "QNIFA": "nifa",
    "CLDFRA_BL": "cldfrac_bl",
    "QKE": "qke",
    "EL_PBL": "el_pbl",
    # Not in RRFS2's lists. Each is the MPAS variable of the same meaning and
    # units, which UPP's outputs of the surface radiation and heat fluxes, sea
    # ice, leaf area index, runoff, the precipitation rate, the frozen fraction
    # and the visibility need, and which UPP otherwise reads as zero. The UPP
    # agent's docs give the choices made among MPAS's variables, which no one who
    # knows UPP's physics has checked
    "GLW": "glw",
    "GRDFLX": "grdflx",
    "ALBSOL": "sfc_albedo",
    "EMISS": "sfc_emiss",
    "SEAICE": "xice",
    "LAI": "lai",
    "UDROFF": "udrunoff",
    "RAINCV": "raincv",
    "SR": "sr",
}

# The profile in use
PROFILE = RELEASE


class Variable(NamedTuple):
    """A variable of an MPAS Registry."""

    dimensions: str
    persistence: str
    units: str
    description: str


class Registry(NamedTuple):
    """The variables of an MPAS Registry, and the arrays that group some of them."""

    variables: dict[str, Variable]
    arrays: dict[str, tuple[str, ...]]


def read_registry(path: str | Path) -> Registry:
    """Read the variables of a processed MPAS Registry.

    Parameters
    ----------
    path : str or Path
        The ``Registry_processed.xml`` of a core, which has the Registries of the
        physics it includes

    Returns
    -------
    Registry
        Each variable with the dimensions it has, from its own entry or its
        array's, and whether it is scratch, and the members of each array

    Raises
    ------
    ValueError
        If the file cannot be read or is not XML.
    """
    variables: dict[str, Variable] = {}
    arrays: dict[str, tuple[str, ...]] = {}

    def add(element: ET.Element, owner: ET.Element) -> None:
        variables[element.get("name", "")] = Variable(
            owner.get("dimensions", ""),
            element.get("persistence") or owner.get("persistence") or "persistent",
            element.get("units", ""),
            element.get("description", ""),
        )

    # The C preprocessor can leave blank lines before the XML declaration, which
    # MPAS's own parser allows and a strict one does not
    try:
        root = ET.fromstring(Path(path).read_text().lstrip())
    except (OSError, ET.ParseError) as e:
        raise ValueError(f"The Registry {path} cannot be read: {e}") from None
    for element in root.iter():
        # A variable is defined by an entry that has dimensions, and an entry
        # without them, in a stream, only names it
        if element.tag == "var" and element.get("dimensions"):
            add(element, element)
        elif element.tag == "var_array" and element.get("dimensions"):
            members = [member for member in element.iter("var") if member.get("name")]
            arrays[element.get("name", "")] = tuple(
                member.get("name", "") for member in members
            )
            for member in members:
                add(member, element)
    return Registry(variables, arrays)


def is_cell_variable(variable: Variable) -> bool:
    """Return whether MPASSIT can interpolate a variable, which it does by cell.

    Parameters
    ----------
    variable : Variable
        A variable of a Registry

    Returns
    -------
    bool
        Whether it is on the cells, and not scratch
    """
    words = set(variable.dimensions.split())
    return (
        "nCells" in words
        and not words & {"nEdges", "nVertices"}
        and variable.persistence != "scratch"
    )


def written(stream_list: str | Path, registry: Registry) -> set[str]:
    """Return the variables a default stream writes already.

    Parameters
    ----------
    stream_list : str or Path
        The install's stream list file of the stream, which names its variables
        and arrays, one to a line
    registry : Registry
        The install's Registry, which says what the arrays hold

    Returns
    -------
    set of str
        The names in the list and the members of the arrays in it, since MPAS
        warns of a variable it is asked to write twice
    """
    names = {
        line.strip()
        for line in Path(stream_list).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("!")
    }
    for name in list(names):
        names.update(registry.arrays.get(name, ()))
    return names


def requested(profile: dict[str, str] | None = None) -> list[str]:
    """Return the MPAS variables a forecast asks its history files to have.

    Parameters
    ----------
    profile : dict, optional
        The profile, by default the one in use

    Returns
    -------
    list of str
        The ``BASE`` variables, then the profile's, each once
    """
    profile = PROFILE if profile is None else profile
    return list(dict.fromkeys([*BASE, *profile.values()]))


def to_write(
    registry: Registry, already: set[str], profile: dict[str, str] | None = None
) -> list[str]:
    """Return the MPAS variables to tell the history stream to write.

    Every one goes in the history files, which MPASSIT reads by any dimensions.
    A physics diagnostic MPAS computes only at the diagnostics stream's times,
    such as ``refl10cm``, is computed at each history time too, since MPASSIT
    needs a diagnostics file at each.

    Parameters
    ----------
    registry : Registry
        The install's Registry. A variable it lacks is left out, as is one MPASSIT
        cannot interpolate, since a profile may name what only another version
        has.
    already : set of str
        What the default streams write, from ``written()``, in either file
    profile : dict, optional
        The profile, by default the one in use

    Returns
    -------
    list of str
        The variables of ``requested()`` that the install has and its streams
        do not write already
    """
    return [
        name
        for name in requested(profile)
        if name in registry.variables
        and is_cell_variable(registry.variables[name])
        and name not in already
    ]


def upp_reads(source: str) -> set[str]:
    """Return the WRF names UPP's MPAS reader reads, from its source.

    Parameters
    ----------
    source : str
        The text of UPP's ``INITPOST_MPAS.F``

    Returns
    -------
    set of str
        The names it passes to ``getVariable``, as ``VarName='<name>'`` or as a
        literal argument
    """
    return set(re.findall(r"VarName\s*=\s*'([A-Za-z0-9_]+)'", source)) | set(
        re.findall(
            r"getVariable\(fileName,DateStr,DataHandle,'([A-Za-z0-9_]+)'", source
        )
    )


def candidates(
    registry: Registry,
    reads: set[str],
    known: set[str],
    profile: dict[str, str] | None = None,
) -> list[str]:
    """Return the variables worth reviewing for a profile, as lines of text.

    A WRF name UPP reads that is also the lower-case name of a variable on the
    cells in the Registry is a candidate. Whether it is the same quantity needs a
    person to decide, as ``ACSNOW`` shows, so this only lists them.

    Parameters
    ----------
    registry : Registry
        The Registry to review
    reads : set of str
        The WRF names UPP reads, from ``upp_reads()``
    known : set of str
        The WRF names that MPASSIT's own lists write already
    profile : dict, optional
        The profile, by default the one in use

    Returns
    -------
    list of str
        For each, the WRF name, the MPAS variable's dimensions, units and description
    """
    profile = PROFILE if profile is None else profile
    # And MPASSIT writes the BASE variables, which it reads itself
    have = set(profile) | known | {name.upper() for name in BASE}
    lines = []
    for wrf in sorted(reads - have):
        variable = registry.variables.get(wrf.lower())
        if variable is not None and is_cell_variable(variable):
            lines.append(
                f"{wrf:<12} {variable.dimensions:<28} [{variable.units}] "
                f"{variable.description}"
            )
    return lines


def main(arguments: list[str]) -> int:
    """Print the variables of a Registry worth reviewing for the profile in use.

    ``python -m chiltepin.agents.mpas._variables <Registry_processed.xml>
    <INITPOST_MPAS.F> <MPASSIT parm directory>`` lists, for an MPAS install's
    Registry, the variables UPP reads that MPASSIT and the profile do not
    provide yet and that the Registry has by the same name, with their
    descriptions, for a person to decide whether they are the same quantity.

    Parameters
    ----------
    arguments : list of str
        The Registry, UPP's ``INITPOST_MPAS.F`` and MPASSIT's ``parm`` directory

    Returns
    -------
    int
        0, or 2 if the arguments are not those three
    """
    if len(arguments) != 3:
        print(main.__doc__)
        return 2
    registry_path, source_path, parm = arguments
    known = {
        words[1]
        for name in FILES
        for words in (
            line.split() for line in (Path(parm) / name).read_text().splitlines()
        )
        if len(words) > 1
    }
    lines = candidates(
        read_registry(registry_path), upp_reads(Path(source_path).read_text()), known
    )
    print(f"{len(lines)} candidates, not in the profile or MPASSIT's lists:")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":  # pragma: no cover
    import sys

    raise SystemExit(main(sys.argv[1:]))
