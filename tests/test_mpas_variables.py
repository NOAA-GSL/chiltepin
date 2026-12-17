# SPDX-License-Identifier: Apache-2.0
"""Tests of the table of variables a forecast writes for MPASSIT and UPP."""

from collections import Counter

from chiltepin.agents.mpas import _forecast, _variables


def test_every_row_is_in_a_list_mpassit_reads():
    assert {name for name, *_ in _variables.VARIABLES} <= set(_variables.FILES)
    assert set(_variables.FILES.values()) == {"history", "diagnostics"}


def test_no_variable_is_in_the_table_twice():
    # By MPAS name in a file, since one is read once, and by the name UPP reads it by
    mpas = Counter(
        (_variables.FILES[name], variable)
        for name, variable, *_ in _variables.VARIABLES
    )
    wrf = Counter(wrf for _, _, wrf, _ in _variables.VARIABLES)
    assert [key for key, count in mpas.items() if count > 1] == []
    assert [key for key, count in wrf.items() if count > 1] == []
    # WRF names are upper case, and MPAS names lower case, as each uses them
    assert all(wrf == wrf.upper() for wrf in wrf_names())
    assert all(mpas == mpas.lower() for _, mpas, _, _ in _variables.VARIABLES)


def wrf_names():
    return [wrf for _, _, wrf, _ in _variables.VARIABLES]


def test_a_stream_is_told_to_write_only_what_its_defaults_do_not():
    history = _variables.written("history")
    diagnostics = _variables.written("diagnostics")
    assert {"znt", "ust", "isltyp", "snownc", "qke"} <= set(history)
    assert {"rainncv", "refl10cm", "swdnb", "swupt"} <= set(diagnostics)
    # Written by MPAS's streams already, or by the scalars in them
    assert not {"hfx", "lh", "hpbl", "vegfra", "nc", "nwfa", "nifa"} & set(history)
    assert "olrtoa" not in diagnostics
    # Each once, and not the ones MPASSIT's history files have beside
    assert len(history) == len(set(history))
    assert not {"zs", "dzs", "ter"} & set(history)
    assert _forecast.HISTORY_EXTRA == ("zs", "dzs", "ter", *history)
    assert _forecast.DIAGNOSTICS_EXTRA == diagnostics


def test_the_entries_of_a_list():
    two_d = dict(_variables.entries("histlist_2d"))
    assert two_d["hfx"] == "HFX" and two_d["isltyp"] == "ISLTYP"
    assert dict(_variables.entries("histlist_3d"))["qke"] == "QKE"
    assert dict(_variables.entries("diaglist"))["swdnb"] == "SWDOWN"
    assert _variables.entries("histlist_soil") == []
