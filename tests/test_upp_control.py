# SPDX-License-Identifier: Apache-2.0
"""Tests of the helpers for UPP's control files and runs."""

import os
import shutil

import pytest

from chiltepin.agents.upp import _control

# A control file as UPP's are: files of fields, and fields turned off in comments
XML = """<?xml version="1.0"?>
<postxml>
  <post_flat_file>
    <paramset>
    <datset>POSTTWO</datset>
    <grid_num>4</grid_num>
    <param>
      <shortname>TMP_ON_SURFACE</shortname>
      <pname>TMP</pname>
    </param>
    <param>
      <shortname>APCP_ON_SURFACE</shortname>
      <pname>APCP</pname>
    </param>
<!--
    <param>
      <shortname>SBT113_ON_TOP_OF_ATMOS</shortname>
    </param>
-->
    </paramset>
    <paramset>
    <datset>POSTNAT</datset>
    <grid_num>4</grid_num>
    <param>
      <shortname>TKE_ON_HYBRID_LVL</shortname>
    </param>
    </paramset>
  </post_flat_file>
</postxml>
"""

# The entry of LAI in UPP's table of available fields
LAI = (
    "    <param>\n"
    "       <post_avblfldidx>254</post_avblfldidx>\n"
    "       <shortname>LAI_ON_SURFACE</shortname>\n"
    "       <pname>LAI</pname>\n"
    "       <fixed_sfc1_type>surface</fixed_sfc1_type>\n"
    "    </param>\n"
)


def test_the_fields_of_a_control_file_leave_out_those_in_comments():
    assert _control.fields(XML) == [
        ("POSTTWO", "TMP_ON_SURFACE"),
        ("POSTTWO", "APCP_ON_SURFACE"),
        ("POSTNAT", "TKE_ON_HYBRID_LVL"),
    ]


def test_fields_left_out_go_and_a_file_without_fields_goes():
    made = _control.without(
        XML, {("POSTTWO", "APCP_ON_SURFACE"), ("POSTNAT", "TKE_ON_HYBRID_LVL")}
    )
    assert _control.fields(made) == [("POSTTWO", "TMP_ON_SURFACE")]
    assert "POSTNAT" not in made and "SBT113" not in made
    assert "<grid_num>4</grid_num>" in made
    # Nothing left out is the control file without its comments
    assert _control.fields(_control.without(XML, set())) == _control.fields(XML)


def test_a_field_to_leave_out_must_be_in_the_control_file():
    # A field of another file, or in a comment, is not the control file's
    for left in (("POSTNAT", "TMP_ON_SURFACE"), ("POSTTWO", "SBT113_ON_TOP_OF_ATMOS")):
        with pytest.raises(
            ValueError,
            match=f"does not list 1 of the fields to leave out, such as {left[1]} in "
            f"{left[0]}",
        ):
            _control.without(XML, {left})


def test_lai_is_marked_as_an_ncep_field():
    available = "<post_avblflds>\n" + LAI + "</post_avblflds>\n"
    marked = _control.table_info(available)
    assert marked.count("<table_info>NCEP</table_info>") == 1
    assert marked.index("<pname>LAI</pname>") < marked.index("<table_info>NCEP")
    # Once is enough, as a UPP that has the fix has it
    assert _control.table_info(marked) == marked


@pytest.mark.parametrize("copies", [0, 2])
def test_a_table_without_one_entry_of_lai_is_refused(copies):
    with pytest.raises(ValueError, match="does not have the entry of LAI"):
        _control.table_info("<post_avblflds>\n" + LAI * copies)


# A stand-in for UPP's preprocessor, which writes the control file, the
# table and the directory it was run from to the file it is told to
PREPROCESSOR = """#!/usr/bin/perl
use strict;
use warnings;
my ($control, $available, $flat) = @ARGV;
exit 0 if $ENV{"CHILTEPIN_TEST_WRITE_NOTHING"};
open(my $out, ">", $flat) or die;
for my $name ($control, $available) {
    open(my $in, "<", "$ENV{PWD}/$name") or die "no $name";
    print {$out} <$in>;
}
print {$out} "PWD $ENV{PWD}\\n";
"""


def write_parm(parm):
    """Write UPP's preprocessor and the files it reads to a parm directory."""
    parm.mkdir(parents=True, exist_ok=True)
    (parm / _control.PREPROCESSOR[0]).write_text(PREPROCESSOR)
    for name in _control.PREPROCESSOR[1:]:
        (parm / name).write_text(f"{name}\n")
    return parm


@pytest.mark.skipif(shutil.which("perl") is None, reason="needs perl")
def test_the_flat_file_is_made_with_upp_s_preprocessor(tmp_path):
    parm = write_parm(tmp_path / "parm")
    work = tmp_path / "work"
    flat = _control.flat_file(parm, "<control/>\n", "<table/>\n", work)
    assert flat == work / _control.FLAT
    # From the control file and table it was given, run where they are
    assert flat.read_text() == f"<control/>\n<table/>\nPWD {work}\n"
    assert all((work / name).is_file() for name in _control.PREPROCESSOR)


@pytest.mark.skipif(shutil.which("perl") is None, reason="needs perl")
def test_a_preprocessor_that_writes_nothing_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CHILTEPIN_TEST_WRITE_NOTHING", "1")
    parm = write_parm(tmp_path / "parm")
    with pytest.raises(RuntimeError, match="UPP's preprocessor made no control file"):
        _control.flat_file(parm, "<control/>\n", "<table/>\n", tmp_path / "work")


def test_a_file_s_md5(tmp_path):
    import hashlib

    (tmp_path / "file").write_bytes(b"UPP" * 500_000)
    assert _control.md5(tmp_path / "file") == hashlib.md5(b"UPP" * 500_000).hexdigest()


def test_the_inputs_upp_did_not_find_are_read_from_its_log():
    log = (
        " Error:         -1 PREC_ACC_C not found in mpassit.nc\n"
        " PREC_ACC_C is used\n"
        " Error:        -1 QKE not found in mpassit.nc\n"
        " Error:   -1 PREC_ACC_C not found in mpassit.nc\n"
    )
    assert _control.not_found(log) == ["PREC_ACC_C", "QKE"]
    assert _control.not_found("") == []


def grib(length):
    """Return a GRIB2 message's bytes, its header giving its length."""
    return b"GRIB" + bytes(4) + length.to_bytes(8, "big") + bytes(length - 16)


def test_the_messages_of_a_grib2_file_are_counted_by_their_headers(tmp_path):
    path = tmp_path / "POSTTWO.GrbF06"
    path.write_bytes(grib(40) + grib(100) + grib(16))
    assert _control.messages(path) == 3
    # What follows the last message is not one
    path.write_bytes(grib(40) + b"7777 and more")
    assert _control.messages(path) == 1
    path.write_bytes(b"")
    assert _control.messages(path) == 0


def stand_in_wgrib2(tmp_path, code=0):
    """Write a wgrib2 that prints a line for its file, and exits with code."""
    program = tmp_path / "bin" / "wgrib2"
    program.parent.mkdir()
    program.write_text(f'#!/bin/sh\necho "1:0:TMP:surface: $1 $2 $3"\nexit {code}\n')
    program.chmod(0o755)
    return program


def test_the_statistics_of_a_file_are_written_beside_it(monkeypatch, tmp_path):
    program = stand_in_wgrib2(tmp_path)
    monkeypatch.setattr(
        _control.shutil,
        "which",
        lambda name: str(program) if name == "wgrib2" else None,
    )
    path = tmp_path / "POSTTWO.GrbF06"
    path.write_bytes(grib(16))
    stats = _control.statistics(path)
    assert stats == tmp_path / "POSTTWO.GrbF06.stats"
    assert stats.read_text() == f"1:0:TMP:surface: {path} -s -stats\n"


def test_without_wgrib2_or_if_it_fails_there_are_no_statistics(monkeypatch, tmp_path):
    path = tmp_path / "POSTTWO.GrbF06"
    path.write_bytes(grib(16))
    monkeypatch.setattr(_control.shutil, "which", lambda name: None)
    assert _control.statistics(path) is None
    program = stand_in_wgrib2(tmp_path, code=8)
    monkeypatch.setattr(_control.shutil, "which", lambda name: str(program))
    assert _control.statistics(path) is None
    assert not os.path.exists(f"{path}.stats")
