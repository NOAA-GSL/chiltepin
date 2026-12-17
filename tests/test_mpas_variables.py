# SPDX-License-Identifier: Apache-2.0
"""Tests of the profile of variables a forecast writes for MPASSIT and UPP."""

from collections import Counter

import pytest

from chiltepin.agents.mpas import _variables

# A small Registry, as the C preprocessor leaves one: blank lines before the XML
# declaration, variables in structs and arrays, and streams that only name them
REGISTRY_XML = """


<?xml version="1.0"?>
<registry model="mpas" core="atmosphere" version="8.9.9">
  <var_struct name="mesh" time_levs="1">
    <var name="zs" type="real" dimensions="nSoilLevelsP1 nCells" units="m" description="soil depths"/>
    <var name="dzs" type="real" dimensions="nSoilLevels nCells" units="m" description="layer thicknesses"/>
    <var name="ter" type="real" dimensions="nCells" units="m" description="terrain"/>
  </var_struct>
  <var_struct name="diag" time_levs="1">
    <var name="hfx" type="real" dimensions="nCells Time" units="W m^{-2}" description="sensible heat flux"/>
    <var name="znt" type="real" dimensions="nCells Time" units="m" description="roughness length"/>
    <var name="isltyp" type="integer" dimensions="nCells" units="unitless" description="soil type"/>
    <var name="qke" type="real" dimensions="nVertLevels nCells Time" units="m2 s-2"
         description="twice the turbulent kinetic energy" packages="bl_mynn_in"/>
    <var name="rainncv" type="real" dimensions="nCells Time" units="mm" description="grid-scale rain"/>
    <var name="ust" type="real" dimensions="nCells Time" units="m s-1" description="friction velocity"
         persistence="scratch"/>
    <var name="u_edge" type="real" dimensions="nVertLevels nEdges Time" units="m s-1" description="wind"/>
    <var name="vort" type="real" dimensions="nVertLevels nVertices Time" units="s-1" description="vorticity"/>
    <var name="glw" type="real" dimensions="nCells Time" units="W m^{-2}" description="downward longwave"/>
    <var name="sr" type="real" dimensions="nCells Time" units="unitless" description="frozen fraction"/>
  </var_struct>
  <var_struct name="state" time_levs="2">
    <var_array name="scalars" type="real" dimensions="nVertLevels nCells Time" persistence="persistent">
      <var name="qv" array_group="moist" units="kg kg^{-1}" description="water vapor"/>
      <var name="nc" array_group="number" units="nb kg^{-1}" description="cloud number"/>
    </var_array>
  </var_struct>
  <streams>
    <stream name="output" type="output">
      <var name="hfx"/>
      <var_array name="scalars"/>
    </stream>
  </streams>
</registry>
"""

OUTPUT_LIST = "! The variables the default history stream writes\nhfx\n\nscalars\n"
DIAGNOSTICS_LIST = "rainncv\n"


def write_registry(directory, text=REGISTRY_XML):
    """Write the Registry, and the stream lists of an install's share directory."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "Registry_processed.xml"
    path.write_text(text)
    return path


def write_stream_lists(share):
    share.mkdir(parents=True, exist_ok=True)
    (share / "stream_list.atmosphere.output").write_text(OUTPUT_LIST)
    (share / "stream_list.atmosphere.diagnostics").write_text(DIAGNOSTICS_LIST)
    return share


# The profile


def test_every_row_is_for_a_file_mpassit_reads():
    assert {file for file, *_ in _variables.PROFILE} == {"history", "diagnostics"}
    assert set(_variables.FILES.values()) == {"history", "diagnostics"}
    assert set(_variables.STREAM_LISTS) == {"history", "diagnostics"}


def test_no_variable_is_in_the_profile_twice():
    # By MPAS name in a file, since one is read once, and by the name UPP reads it by
    mpas = Counter((file, variable) for file, variable, _ in _variables.PROFILE)
    wrf = Counter(wrf for _, _, wrf in _variables.PROFILE)
    assert [key for key, count in mpas.items() if count > 1] == []
    assert [key for key, count in wrf.items() if count > 1] == []
    # WRF names are upper case, and MPAS names lower case, as each uses them
    assert all(name == name.upper() for name in wrf)
    assert all(variable == variable.lower() for _, variable, _ in _variables.PROFILE)


def test_the_profile_is_the_release_one():
    assert _variables.PROFILE is _variables.RELEASE


def test_the_variables_of_a_file_a_profile_asks_for():
    assert _variables.requested("history")[:3] == ["zs", "dzs", "ter"]
    assert {"hfx", "znt", "isltyp", "qke", "nc"} <= set(_variables.requested("history"))
    assert _variables.requested("diagnostics")[:2] == ["rainncv", "snowncv"]
    assert "olrtoa" in _variables.requested("diagnostics")
    rows = (
        ("history", "znt", "ZNT"),
        ("history", "zs", "ZS"),
        ("diagnostics", "znt", "ZNT2"),
    )
    # The base variables first, and each once
    assert _variables.requested("history", rows) == ["zs", "dzs", "ter", "znt"]
    assert _variables.requested("diagnostics", rows) == ["znt"]


# The Registry


def test_a_registry_has_its_variables_arrays_and_what_they_are(tmp_path):
    registry = _variables.read_registry(write_registry(tmp_path))
    hfx = registry.variables["hfx"]
    assert hfx == _variables.Variable(
        "nCells Time", "persistent", "W m^{-2}", "sensible heat flux"
    )
    assert registry.variables["ust"].persistence == "scratch"
    # A member has its array's dimensions, and an array's own entry is not a variable
    assert registry.variables["nc"].dimensions == "nVertLevels nCells Time"
    assert registry.arrays == {"scalars": ("qv", "nc")}
    assert "scalars" not in registry.variables


@pytest.mark.parametrize(
    ("dimensions", "persistence", "expected"),
    [
        ("nCells Time", "persistent", True),
        ("nVertLevels nCells Time", "persistent", True),
        ("nSoilLevels nCells", "persistent", True),
        ("nVertLevels nEdges Time", "persistent", False),
        ("nVertLevels nVertices Time", "persistent", False),
        ("nCells nEdges", "persistent", False),
        ("nCells Time", "scratch", False),
        ("", "persistent", False),
    ],
)
def test_mpassit_interpolates_the_variables_on_cells(dimensions, persistence, expected):
    variable = _variables.Variable(dimensions, persistence, "", "")
    assert _variables.is_cell_variable(variable) is expected


@pytest.mark.parametrize("text", ["<registry>", "not XML", ""])
def test_a_registry_that_is_not_xml_is_refused(tmp_path, text):
    path = write_registry(tmp_path, text)
    with pytest.raises(ValueError, match="The Registry .* cannot be read"):
        _variables.read_registry(path)


def test_a_registry_that_is_not_there_is_refused(tmp_path):
    with pytest.raises(ValueError, match="Registry_processed.xml cannot be read"):
        _variables.read_registry(tmp_path / "Registry_processed.xml")


# What is written and what to write


def test_a_default_stream_writes_what_its_list_names_and_what_its_arrays_hold(tmp_path):
    registry = _variables.read_registry(write_registry(tmp_path))
    share = write_stream_lists(tmp_path / "share")
    names = _variables.written(share / "stream_list.atmosphere.output", registry)
    # Comments and blank lines are not names, and the array's members are written
    assert names == {"hfx", "scalars", "qv", "nc"}


def test_a_stream_is_told_to_write_what_the_install_has_and_does_not_write(tmp_path):
    registry = _variables.read_registry(write_registry(tmp_path))
    rows = (
        ("history", "hfx", "HFX"),  # written by the default stream
        ("history", "znt", "ZNT"),
        ("history", "isltyp", "ISLTYP"),
        ("history", "qke", "QKE"),
        ("history", "nc", "QNCLOUD"),  # in the scalars the stream writes
        ("history", "not_in_this_mpas", "FORKONLY"),
        ("history", "ust", "UST"),  # scratch
        ("history", "u_edge", "UEDGE"),  # on edges
        ("history", "vort", "VORT"),  # on vertices
        ("diagnostics", "rainncv", "RAINNCV"),  # written by the diagnostics stream
        ("diagnostics", "glw", "GLW"),
    )
    share = write_stream_lists(tmp_path / "share")
    written = _variables.written(share / "stream_list.atmosphere.output", registry)
    assert _variables.to_write("history", registry, written, rows) == [
        "zs",
        "dzs",
        "ter",
        "znt",
        "isltyp",
        "qke",
    ]
    nothing = set()
    assert _variables.to_write("diagnostics", registry, nothing, rows) == [
        "rainncv",
        "glw",
    ]
    # With the default profile
    assert "znt" in _variables.to_write("history", registry, written)


# Reviewing a profile


def test_the_wrf_names_upp_reads_are_found_in_its_source():
    source = """
      VarName='ACSNOW'
      call getVariable(fileName,DateStr,DataHandle,VarName,DUMMY,IM)
      call getVariable(fileName,DateStr,DataHandle,'QKE',DUM3D,IM)
      VarName = 'T'
      ! getVariable(x) is not a read of a name
    """
    assert _variables.upp_reads(source) == {"ACSNOW", "QKE", "T"}


def test_the_candidates_are_what_upp_reads_that_the_registry_has_by_name(tmp_path):
    registry = _variables.read_registry(write_registry(tmp_path))
    reads = {"GLW", "SR", "HFX", "ZNT", "UST", "U_EDGE", "NOT_THERE", "Q2"}
    rows = (("history", "hfx", "HFX"),)
    lines = _variables.candidates(registry, reads, {"ZNT"}, rows)
    # Not in the profile or MPASSIT's lists, and on the cells, and not scratch
    assert [line.split()[0] for line in lines] == ["GLW", "SR"]
    assert "[W m^{-2}] downward longwave" in lines[0]
    assert "nCells Time" in lines[0]
    assert _variables.candidates(registry, {"HFX"}, set()) == []


def test_the_review_prints_the_candidates(tmp_path, capsys):
    registry = write_registry(tmp_path)
    source = tmp_path / "INITPOST_MPAS.F"
    source.write_text("VarName='GLW'\nVarName='HFX'\nVarName='Q2'\n")
    parm = tmp_path / "parm"
    parm.mkdir()
    for name in _variables.FILES:
        (parm / name).write_text("q2\t\tQ2\n")
    assert _variables.main([str(registry), str(source), str(parm)]) == 0
    printed = capsys.readouterr().out
    assert "candidates, not in the profile or MPASSIT's lists:" in printed
    assert "GLW" in printed and "Q2" not in printed
    assert _variables.main(["only one"]) == 2
    assert "python -m chiltepin.agents.mpas._variables" in capsys.readouterr().out
