# SPDX-License-Identifier: Apache-2.0
"""Helpers for UPP's control files and runs, whichever model it posts.

UPP writes the fields its control file lists to GRIB2 files. Its XML control
file is made into the flat file UPP reads with UPP's own preprocessor, after
fields are left out of it. These helpers do that, and read what a run wrote.
Only the standard library is imported, so they run wherever the agent's tasks do.
"""

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

# UPP's table of the fields it can write, in its source's parm
AVAILABLE = "post_avblflds.xml"
# What UPP's preprocessor needs, also in parm
PREPROCESSOR = (
    "PostXMLPreprocessor.pl",
    "POST-XML-Library-NT.pl",
    "EMC_POST_Avblflds_Schema.xsd",
    "EMC_POST_CTRL_Schema.xsd",
)
# The files UPP reads from its run directory
LOOKUPS = ("hires_micro_lookup.dat", "nam_micro_lookup.dat", "rap_micro_lookup.dat")
TABLE = "params_grib2_tbl_new"
FLAT = "postxconfig-NT.txt"


def _strip_comments(xml: str) -> str:
    """Return XML without its comments, which UPP's control files use to turn fields off."""
    return re.sub(r"<!--.*?-->", "", xml, flags=re.DOTALL)


def fields(xml: str) -> list[tuple[str, str]]:
    """Return the fields a control file lists.

    Parameters
    ----------
    xml : str
        The control file, as UPP's XML

    Returns
    -------
    list of tuple
        Each field's file, such as ``"POSTTWO"``, and name, such as
        ``"TMP_ON_SPEC_HGT_LVL_ABOVE_GRND_2m"``, in order. Fields in comments
        are not listed.
    """
    found = []
    for dataset, body in re.findall(
        r"<datset>(.*?)</datset>(.*?)</paramset>", _strip_comments(xml), re.DOTALL
    ):
        for name in re.findall(r"<shortname>(.*?)</shortname>", body):
            found.append((dataset, name))
    return found


def table_info(available: str) -> str:
    """Return UPP's table of available fields with LAI marked as an NCEP field.

    UPP looks each field up in its GRIB2 table by name. LAI is in the table as an
    NCEP local field, but UPP's file does not say so, so it aborts when it looks
    LAI up.

    Parameters
    ----------
    available : str
        UPP's ``post_avblflds.xml``

    Returns
    -------
    str
        The same, with ``<table_info>NCEP</table_info>`` in LAI's entry

    Raises
    ------
    ValueError
        If LAI's entry is not as it was in the UPP the agent was made for, and
        does not have the mark already.
    """
    old = "<shortname>LAI_ON_SURFACE</shortname>\n       <pname>LAI</pname>\n"
    new = old + "       <table_info>NCEP</table_info>\n"
    if new in available:
        return available
    if available.count(old) != 1:
        raise ValueError(
            "UPP's post_avblflds.xml does not have the entry of LAI the agent "
            "marks as an NCEP field. UPP is not the version the agent was made for"
        )
    return available.replace(old, new)


def flat_file(parm: Path, xml: str, available: str, workdir: Path) -> Path:
    """Make UPP's flat control file from a control file, with UPP's own preprocessor.

    Parameters
    ----------
    parm : Path
        UPP's ``parm`` directory, which has the preprocessor
    xml : str
        The control file
    available : str
        The table of available fields
    workdir : Path
        A directory to work in, which is made

    Returns
    -------
    Path
        The flat file, ``workdir/postxconfig-NT.txt``

    Raises
    ------
    RuntimeError
        If the preprocessor makes no file. The message has its output.
    """
    workdir.mkdir(parents=True, exist_ok=True)
    for name in PREPROCESSOR:
        shutil.copy(parm / name, workdir / name)
    (workdir / "control.xml").write_text(xml)
    (workdir / AVAILABLE).write_text(available)
    # The preprocessor finds its files by the PWD variable, not the directory
    env = {**os.environ, "PWD": str(workdir), "LC_ALL": "C"}
    done = subprocess.run(
        ["perl", PREPROCESSOR[0], "control.xml", AVAILABLE, FLAT],
        cwd=workdir,
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
    )
    flat = workdir / FLAT
    if not flat.is_file() or flat.stat().st_size == 0:
        raise RuntimeError(
            "UPP's preprocessor made no control file. Its output:\n"
            f"{(done.stdout + done.stderr)[-1500:]}"
        )
    return flat


def md5(path: Path) -> str:
    """Return a file's MD5, as hex.

    Parameters
    ----------
    path : Path
        The file

    Returns
    -------
    str
        Its MD5
    """
    digest_ = hashlib.md5(usedforsecurity=False)
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest_.update(chunk)
    return digest_.hexdigest()


def not_found(log: str) -> list[str]:
    """Return the inputs UPP did not find in its file, from its log.

    Parameters
    ----------
    log : str
        UPP's output

    Returns
    -------
    list of str
        The names, once each, in the order UPP asked for them
    """
    names = re.findall(r"Error:\s*-?\d+\s+(\S+)\s+not found in", log)
    return list(dict.fromkeys(names))


def messages(path: Path) -> int:
    """Return how many GRIB2 messages a file has.

    Parameters
    ----------
    path : Path
        The file

    Returns
    -------
    int
        The count, from each message's header, which gives its length
    """
    count = 0
    with open(path, "rb") as stream:
        while True:
            head = stream.read(16)
            if len(head) < 16 or head[:4] != b"GRIB":
                break
            count += 1
            length = int.from_bytes(head[8:16], "big")
            stream.seek(length - 16, os.SEEK_CUR)
    return count


def statistics(path: Path) -> Path | None:
    """Write the statistics of each message of a GRIB2 file, if ``wgrib2`` is there.

    Parameters
    ----------
    path : Path
        The file

    Returns
    -------
    Path or None
        ``<path>.stats``, which has a line for each message, with its name, level and
        count, minimum, mean and maximum, or None if there is no ``wgrib2``
        on the resource's path or it fails
    """
    wgrib2 = shutil.which("wgrib2")
    if wgrib2 is None:
        return None
    done = subprocess.run(
        [wgrib2, str(path), "-s", "-stats"],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if done.returncode != 0:
        return None
    target = path.with_name(path.name + ".stats")
    target.write_text(done.stdout)
    return target


def without(xml: str, left: set[tuple[str, str]]) -> str:
    """Return a control file without some of its fields.

    Parameters
    ----------
    xml : str
        UPP's control file
    left : set of tuple
        The fields to leave out, by their file and name, as ``fields()`` gives
        them

    Returns
    -------
    str
        The control file, without comments and the fields left out, and without
        a file that has none left

    Raises
    ------
    ValueError
        If a field to leave out is not in the control file, so the list and
        UPP's file do not match.
    """
    absent = sorted(set(left) - set(fields(xml)))
    if absent:
        raise ValueError(
            f"UPP's control file does not list {len(absent)} of the fields to "
            f"leave out, such as {absent[0][1]} in {absent[0][0]}. UPP's files "
            "are not the version the agent's lists were made for"
        )

    def paramset(match: re.Match[str]) -> str:
        text = match.group(0)
        dataset = re.search(r"<datset>(.*?)</datset>", text, re.DOTALL)
        assert dataset is not None
        kept = []
        for block in re.findall(r"<param>.*?</param>", text, re.DOTALL):
            name = re.search(r"<shortname>(.*?)</shortname>", block, re.DOTALL)
            assert name is not None
            if (dataset.group(1), name.group(1)) not in left:
                kept.append(block)
        if not kept:
            return ""
        return text.split("<param>")[0] + "\n".join(kept) + "\n    </paramset>"

    return re.sub(
        r"<paramset>.*?</paramset>", paramset, _strip_comments(xml), flags=re.DOTALL
    )
