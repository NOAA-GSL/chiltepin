# SPDX-License-Identifier: Apache-2.0
"""Tests of what UPP needs to post an MPAS forecast from MPASSIT's files."""

import shutil

import pytest

from chiltepin.agents.upp import _control, _mpas
from tests.test_upp_control import LAI, write_parm


def control_xml(extra=()):
    """Return a control file with every field the lists leave out, and ``extra``."""
    by_file = {}
    for dataset, name in sorted(set(_mpas.left_out("wsm6")) | set(extra)):
        by_file.setdefault(dataset, []).append(name)
    paramsets = "".join(
        f"    <paramset>\n    <datset>{dataset}</datset>\n"
        + "".join(
            f"    <param>\n      <shortname>{name}</shortname>\n    </param>\n"
            for name in names
        )
        + "    </paramset>\n"
        for dataset, names in by_file.items()
    )
    return (
        f"<postxml>\n  <post_flat_file>\n{paramsets}  </post_flat_file>\n</postxml>\n"
    )


KEPT = {("POSTTWO", "TMP_ON_SURFACE"), ("POSTPRS", "HGT_ON_ISOBARIC_SFC")}


@pytest.mark.parametrize(
    ("physics", "suite"),
    [
        ({"config_physics_suite": "convection_permitting"}, "thompson"),
        ({"config_physics_suite": "mesoscale_reference"}, "wsm6"),
        # A scheme the namelist sets wins over its suite's
        (
            {
                "config_physics_suite": "mesoscale_reference",
                "config_microp_scheme": "mp_thompson_aerosols",
            },
            "thompson",
        ),
        # A forecast made before the agent set the suite ran MPAS's default
        ({}, "wsm6"),
    ],
)
def test_a_forecast_s_control_file_is_its_microphysics(physics, suite):
    assert _mpas.suite_of({"physics": physics}) == suite


@pytest.mark.parametrize(
    ("physics", "named"),
    [
        ({"config_microp_scheme": "mp_kessler"}, "'mp_kessler'"),
        ({"config_physics_suite": "hrrrv5"}, "an unknown scheme"),
    ],
)
def test_other_microphysics_is_refused(physics, named):
    with pytest.raises(
        ValueError, match=f"WSM6 or the Thompson microphysics, not {named}"
    ):
        _mpas.suite_of({"physics": physics})


def test_wsm6_leaves_out_more_than_thompson_and_each_says_why():
    thompson, wsm6 = _mpas.left_out("thompson"), _mpas.left_out("wsm6")
    assert set(thompson) < set(wsm6)
    assert all(why.strip() for why in wsm6.values())
    # Each is left out once, for one reason
    for dataset, names in _mpas.LEFT_OUT_WSM6.items():
        assert not set(names) & set(_mpas.LEFT_OUT.get(dataset, {}))
    # The cloud cover, which UPP reads only from the MYNN boundary layer's
    assert ("POSTTWO", "LCDC_ON_LOW_CLOUD_LYR") in set(wsm6) - set(thompson)
    assert ("POSTTWO", "BUCKET_APCP_ON_SURFACE") in thompson


def test_the_digest_of_a_suite_s_fields_is_its_own():
    assert _mpas.digest("thompson") != _mpas.digest("wsm6")
    assert _mpas.digest("wsm6") == _mpas.digest("wsm6")
    assert len(_mpas.digest("wsm6")) == 32


def test_a_suite_s_control_file_has_the_fields_it_does_not_leave_out():
    xml = control_xml(KEPT)
    thompson = set(_control.fields(_mpas.control_xml(xml, "thompson")))
    wsm6 = set(_control.fields(_mpas.control_xml(xml, "wsm6")))
    assert wsm6 == KEPT
    assert thompson == KEPT | (
        set(_mpas.left_out("wsm6")) - set(_mpas.left_out("thompson"))
    )


def test_a_control_file_that_lacks_a_field_to_leave_out_is_refused():
    xml = control_xml(KEPT).replace("<shortname>LCDC_ON_LOW_CLOUD_LYR</shortname>", "")
    with pytest.raises(ValueError, match="such as LCDC_ON_LOW_CLOUD_LYR in POSTTWO"):
        _mpas.control_xml(xml, "wsm6")


@pytest.mark.skipif(shutil.which("perl") is None, reason="needs perl")
def test_an_install_s_control_files_are_made_from_upp_s(tmp_path):
    share = tmp_path / "share"
    parm = write_parm(share / "parm")
    (parm / "mpas").mkdir()
    (parm / _mpas.CONTROL).write_text(control_xml(KEPT))
    (parm / _control.AVAILABLE).write_text("<post_avblflds>\n" + LAI)
    made = _mpas.make_controls(share)
    assert set(made) == set(_mpas.SUITES)
    for suite in _mpas.SUITES:
        flat = share / "control" / f"{suite}.txt"
        assert made[suite] == _control.md5(flat)
        text = flat.read_text()
        # The suite's control file, with the table that marks LAI
        assert "TMP_ON_SURFACE" in text and "<table_info>NCEP" in text
        assert ("LCDC_ON_LOW_CLOUD_LYR" in text) == (suite == "thompson")
    # The directories it worked in are gone
    assert sorted(path.name for path in share.iterdir()) == ["control", "parm"]


def test_an_mpassit_file_s_time_is_in_its_name():
    assert _mpas.stamp("/r/mpassit.2024-06-01_18.00.00.nc") == "2024-06-01_18.00.00"
    with pytest.raises(ValueError, match="is not named mpassit.<time>.nc"):
        _mpas.stamp("/r/history.2024-06-01_18.00.00.nc")


def test_the_configuration_of_a_time_posts_mpassit_s_file_as_mpas():
    links = {"params_grib2_tbl_new": "/u/share/parm/params_grib2_tbl_new"}
    config = _mpas.config_of(
        "/u/share/control/wsm6.txt",
        "/u/bin/upp.x",
        "/r/2024-06-01_18.00.00",
        links,
        "mpassit.2024-06-01_18.00.00.nc",
        "2024-06-01T18:00:00Z",
    )["upp"]
    assert config["control_file"] == "/u/share/control/wsm6.txt"
    assert config["files_to_link"] == links
    assert config["rundir"] == "/r/2024-06-01_18.00.00"
    assert config["execution"] == {
        "executable": "/u/bin/upp.x",
        "mpicmd": "$PARSL_MPI_PREFIX",
        "envcmds": ["export OMP_NUM_THREADS=1"],
    }
    assert config["namelist"]["update_values"]["model_inputs"] == {
        "filename": "mpassit.2024-06-01_18.00.00.nc",
        "filenameflux": "mpassit.2024-06-01_18.00.00.nc",
        "ioform": "netcdfpara",
        "grib": "grib2",
        "datestr": "2024-06-01_18:00:00",
        "modelname": "RAPR",
        "submodelname": "MPAS",
        "filenameflat": "postxconfig-NT.txt",
    }


def test_the_configuration_is_valid_for_uwtools(tmp_path):
    import datetime as dt

    from uwtools.api.upp import UPP

    (tmp_path / "wsm6.txt").write_text("1\n1\nPOSTTWO\n")
    config = _mpas.config_of(
        str(tmp_path / "wsm6.txt"),
        "/u/bin/upp.x",
        str(tmp_path / "run"),
        {"mpassit.2024-06-01_18.00.00.nc": "/r/mpassit.2024-06-01_18.00.00.nc"},
        "mpassit.2024-06-01_18.00.00.nc",
        "2024-06-01T18:00:00Z",
    )
    driver = UPP(
        cycle=dt.datetime(2024, 6, 1, 12),
        leadtime=dt.timedelta(hours=6),
        config=config,
    )
    assert driver.config["control_file"] == str(tmp_path / "wsm6.txt")
