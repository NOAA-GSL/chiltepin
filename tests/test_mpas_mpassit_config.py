# SPDX-License-Identifier: Apache-2.0
"""Tests of MPASSIT's variable lists, times and target grids."""

import math

import numpy as np
import pytest
from netCDF4 import Dataset

from chiltepin.agents.mpas import _mpassit

FORECAST = "/run/forecast"


def history(hour):
    return f"{FORECAST}/history.2024-06-01_{hour:02d}.00.00.nc"


def diag(hour):
    return f"{FORECAST}/diag.2024-06-01_{hour:02d}.00.00.nc"


def write_mesh(path, lat, lon, mask=None, spacing=10000.0, dc=None):
    """Write the variables of a mesh that derive_grid() reads, in degrees."""
    with Dataset(path, "w") as data:
        data.createDimension("nCells", lat.size)
        data.createDimension("nEdges", lat.size)
        data.createDimension("one", 1)
        data.createVariable("latCell", "f8", ("nCells",))[:] = np.radians(lat)
        data.createVariable("lonCell", "f8", ("nCells",))[:] = np.radians(lon)
        data.createVariable("nominalMinDc", "f8", ("one",))[:] = [spacing]
        edges = np.full(lat.size, spacing if dc is None else dc)
        data.createVariable("dcEdge", "f8", ("nEdges",))[:] = edges
        if mask is not None:
            data.createVariable("bdyMaskCell", "i4", ("nCells",))[:] = mask
    return str(path)


def regional_mesh(path, rings=7, cells=45, center=(40.0, -105.0)):
    """Write a square of cells about a center, 10 km apart, with boundary rings."""
    step_lat = 10 / _mpassit._KM_PER_DEGREE
    step_lon = step_lat / math.cos(math.radians(center[0]))
    index = np.arange(cells) - cells // 2
    j, i = np.meshgrid(index, index, indexing="ij")
    lat = center[0] + j * step_lat
    lon = center[1] + i * step_lon
    # The boundary rings count in from the edge, as MPAS's do
    ring = np.minimum.reduce([j - j.min(), j.max() - j, i - i.min(), i.max() - i]) + 1
    mask = np.where(ring <= rings, rings + 1 - ring, 0)
    return write_mesh(path, lat.ravel(), lon.ravel(), mask.ravel())


# Times


def test_a_stamp_is_the_time_of_a_name():
    assert _mpassit.stamp(history(18)) == "2024-06-01_18.00.00"
    assert _mpassit.time_of("2024-06-01_18.00.00").hour == 18
    assert _mpassit.output_name("2024-06-01_18.00.00") == (
        "mpassit.2024-06-01_18.00.00.nc"
    )


def test_a_file_not_named_for_a_time_is_refused():
    with pytest.raises(ValueError, match="history.nc is not named for a time"):
        _mpassit.stamp("/run/history.nc")


def test_the_times_are_those_with_both_files():
    found = _mpassit.times(
        [history(18), history(12), history(15)],
        [diag(hour) for hour in range(12, 17)],
    )
    assert found == [
        {
            "stamp": f"2024-06-01_{hour}.00.00",
            "history": history(hour),
            "diagnostics": diag(hour),
        }
        for hour in (12, 15)
    ]


def test_a_forecast_with_no_time_of_both_is_refused():
    with pytest.raises(ValueError, match="no history file at the time of a"):
        _mpassit.times([history(12)], [diag(13)])


# Variable lists


def write_parm(directory, lists=None):
    lists = lists or {
        "histlist_2d": "surface_pressure\t\tPSFC\nsnow\t\tSNOW\n",
        "histlist_3d": "theta\t\tT\n\nni      QNICE\nqv QVAPOR\n",
        "histlist_soil": "tslb TSLB\n",
        "diaglist": "t2m\t\tT2\nrefl10cm REFL_10CM\n",
    }
    directory.mkdir()
    for name, text in lists.items():
        (directory / name).write_text(text)
    return directory


def test_a_list_has_each_variable_and_its_line():
    assert _mpassit.read_list("a  A\n\n  \nb\tB\n") == [("a", "a  A"), ("b", "b\tB")]


@pytest.fixture
def no_extra_variables(monkeypatch):
    """Leave the profile's variables out of the lists."""
    monkeypatch.setattr(_mpassit._variables, "PROFILE", {})


def dims(*names, nvert=False, soil=False):
    """Return the dimensions of a variable of a file, by what it has."""
    return (
        ("Time", "nCells")
        + (("nVertLevels",) if nvert else ())
        + (("nSoilLevels",) if soil else ())
        + tuple(names)
    )


# The variables of the history files of write_parm()'s lists
HISTORY = {
    "surface_pressure": dims(),
    "snow": dims(),
    "theta": dims(nvert=True),
    "qv": dims(nvert=True),
    "tslb": dims(soil=True),
}


def test_the_lists_keep_only_the_variables_the_files_have(tmp_path, no_extra_variables):
    parm = write_parm(tmp_path / "parm")
    lists, dropped = _mpassit.filter_lists(parm, HISTORY, {"t2m": dims()})
    assert lists == {
        "histlist_2d": "surface_pressure\t\tPSFC\nsnow\t\tSNOW\n",
        "histlist_3d": "theta\t\tT\nqv QVAPOR\n",
        "histlist_soil": "tslb TSLB\n",
        "diaglist": "t2m\t\tT2\n",
    }
    assert dropped == {"histlist_3d": ["ni"], "diaglist": ["refl10cm"]}


def test_a_list_s_variable_in_the_other_file_goes_in_its_list(
    tmp_path, no_extra_variables
):
    parm = write_parm(tmp_path / "parm")
    (parm / "diaglist").write_text("t2m T2\nrefl10cm REFL_10CM\nsnow SNOW\nqv QV\n")
    lists, dropped = _mpassit.filter_lists(
        parm,
        {**HISTORY, "refl10cm": dims(nvert=True)},
        {"t2m": dims(), "theta": dims(nvert=True), "ni": dims(nvert=True)},
    )
    # The 3D reflectivity a forecast writes in its history files is read from
    # them, and a variable in two lists is read once
    assert lists["histlist_3d"] == "theta\t\tT\nqv QVAPOR\nrefl10cm REFL_10CM\n"
    assert lists["diaglist"] == "t2m T2\n"
    # A variable with levels in the diagnostics files only is not read from them
    assert dropped == {"histlist_3d": ["ni"]}


def test_the_profile_s_variables_are_added_to_the_list_their_dimensions_call_for(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(
        _mpassit._variables,
        "PROFILE",
        {
            "HFX": "hfx",
            "ZNT": "znt",
            # In the lists already by its MPAS name, and by its WRF name
            "SNOWDEPTH": "snow",
            "PSFC": "other",
            "QKE": "qke",
            "SMOIS": "smois",
            # In both files, read from the history files
            "SWDOWN": "swdnb",
            "OLR": "olrtoa",
            # With levels, in the diagnostics files only
            "REFL": "refl",
        },
    )
    parm = write_parm(tmp_path / "parm")
    lists, dropped = _mpassit.filter_lists(
        parm,
        {
            **HISTORY,
            "other": dims(),
            "hfx": dims(),
            "qke": dims(nvert=True),
            "smois": dims(soil=True),
            "swdnb": dims(),
        },
        {
            "t2m": dims(),
            "swdnb": dims(),
            "olrtoa": dims(),
            "refl": dims(nvert=True),
        },
    )
    assert lists["histlist_2d"] == (
        "surface_pressure\t\tPSFC\nsnow\t\tSNOW\nhfx\t\tHFX\nswdnb\t\tSWDOWN\n"
    )
    assert lists["histlist_3d"] == "theta\t\tT\nqv QVAPOR\nqke\t\tQKE\n"
    assert lists["histlist_soil"] == "tslb TSLB\nsmois\t\tSMOIS\n"
    assert lists["diaglist"] == "t2m\t\tT2\nolrtoa\t\tOLR\n"
    # The lists' own that the files lack, and the profile's, apart
    assert dropped == {
        "histlist_3d": ["ni"],
        "diaglist": ["refl10cm"],
        "extra": ["znt", "refl"],
    }


def test_a_wrf_name_of_a_variable_the_files_lack_is_left_to_the_profile(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(_mpassit._variables, "PROFILE", {"REFL_10CM": "refl"})
    parm = write_parm(tmp_path / "parm")
    lists, dropped = _mpassit.filter_lists(
        parm, HISTORY, {"t2m": dims(), "refl": dims()}
    )
    # The list's refl10cm, which the files lack, gives REFL_10CM to refl
    assert lists["diaglist"] == "t2m\t\tT2\nrefl\t\tREFL_10CM\n"
    assert dropped["diaglist"] == ["refl10cm"]


@pytest.mark.parametrize(
    ("file", "dimensions", "name"),
    [
        ("diagnostics", dims(), "diaglist"),
        ("diagnostics", dims(nvert=True), None),
        ("diagnostics", dims(soil=True), None),
        ("history", dims(soil=True), "histlist_soil"),
        ("history", dims(nvert=True), "histlist_3d"),
        ("history", ("Time", "nCells", "nVertLevelsP1"), "histlist_3d"),
        ("history", dims(), "histlist_2d"),
    ],
)
def test_a_variable_goes_to_the_list_its_dimensions_call_for(file, dimensions, name):
    assert _mpassit.list_of(file, dimensions) == name


def test_a_missing_list_is_refused(tmp_path):
    parm = tmp_path / "parm"
    parm.mkdir()
    with pytest.raises(ValueError, match="MPASSIT's histlist_2d is not in"):
        _mpassit.filter_lists(parm, {}, {})


def test_a_list_that_keeps_nothing_is_refused(tmp_path, no_extra_variables):
    parm = write_parm(tmp_path / "parm")
    with pytest.raises(
        ValueError,
        match="The run's files have no variable for MPASSIT's diaglist, which "
        "MPASSIT reads from the diagnostics file",
    ):
        _mpassit.filter_lists(parm, HISTORY, {"other": dims()})


def test_the_variables_of_a_file(tmp_path):
    path = tmp_path / "file.nc"
    with Dataset(path, "w") as data:
        data.createDimension("n", 1)
        data.createVariable("t2m", "f4", ("n",))
    assert _mpassit.variables(str(path)) == {"t2m": ("n",)}


def test_an_unreadable_file_has_no_variables(tmp_path):
    path = tmp_path / "file.nc"
    path.write_text("not netCDF")
    with pytest.raises(ValueError, match="file.nc cannot be read"):
        _mpassit.variables(str(path))


def test_the_missing_values_of_each_variable(tmp_path):
    path = tmp_path / "out.nc"
    u = np.zeros((1, 2, 2))
    u[0, 0, :] = -9999.0
    with Dataset(path, "w") as data:
        data.createDimension("Time", 1)
        data.createDimension("y", 2)
        data.createDimension("x", 2)
        data.createVariable("U", "f4", ("Time", "y", "x"))[:] = u
        data.createVariable("T", "f4", ("Time", "y", "x"))[:] = np.ones((1, 2, 2))
        # A coordinate, of one dimension, is not counted
        data.createVariable("x", "f4", ("x",))[:] = [-9999.0, 0]
    assert _mpassit.missing_values(str(path)) == {"U": 2}


def test_the_missing_values_of_an_unreadable_file(tmp_path):
    path = tmp_path / "out.nc"
    path.write_text("not netCDF")
    with pytest.raises(ValueError, match="out.nc cannot be read"):
        _mpassit.missing_values(str(path))


# Target grids


LAMBERT = {
    "type": "lambert",
    "nx": 80,
    "ny": 60,
    "dx": 10000.0,
    "dy": 10000,
    "ref_lat": 40.0,
    "ref_lon": -105.0,
    "truelat1": 40.0,
    "stand_lon": -105.0,
}


def test_a_grid_is_checked_and_copied():
    grid = _mpassit.check_grid(LAMBERT)
    assert grid == LAMBERT and grid is not LAMBERT
    # A global grid takes its spacing from nx and ny, and a regional one has its own
    globe = {"type": "lat-lon", "nx": 73, "ny": 37, "is_regional": False}
    assert _mpassit.check_grid({**globe, "stand_lon": 0.0})
    regional = {"type": "lat-lon", "nx": 20, "ny": 10, "dx": 0.5, "dy": 0.5}
    assert _mpassit.check_grid({**regional, "ref_lat": 40, "ref_lon": -105})
    # A Mercator grid needs no stand_lon, which WRF's projection does not use
    mercator = {k: v for k, v in LAMBERT.items() if k != "stand_lon"}
    assert _mpassit.check_grid({**mercator, "type": "mercator"})


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        ([], "target_grid must be a dict, got list"),
        ({**LAMBERT, "proj": 1}, "Unknown target_grid keys: proj. Valid keys: dx"),
        ({**LAMBERT, "type": "Lambert"}, "type must be one of lambert, mercator"),
        ({"nx": 2, "ny": 2}, "type must be one of"),
        ({**LAMBERT, "nx": 1}, "nx must be a whole number of at least 2, got 1"),
        ({**LAMBERT, "ny": 60.0}, "ny must be a whole number"),
        ({**LAMBERT, "nx": True}, "nx must be a whole number"),
        ({**LAMBERT, "is_regional": "yes"}, "is_regional must be True or False"),
        ({**LAMBERT, "dx": "10km"}, "dx must be a number, got '10km'"),
        ({**LAMBERT, "ref_lat": False}, "ref_lat must be a number"),
        ({**LAMBERT, "dx": float("nan")}, "dx must be a number, got nan"),
        ({**LAMBERT, "ref_lon": float("inf")}, "ref_lon must be a number"),
        ({**LAMBERT, "dx": 0}, "dx must be positive, got 0"),
        ({**LAMBERT, "dy": -1.0}, "dy must be positive, got -1.0"),
        (
            {k: v for k, v in LAMBERT.items() if k not in ("truelat1", "ref_lat")},
            "A lambert target_grid needs ref_lat, truelat1",
        ),
        (
            {k: v for k, v in LAMBERT.items() if k != "stand_lon"},
            "A lambert target_grid needs stand_lon",
        ),
        (
            {**{k: v for k, v in LAMBERT.items() if k != "dx"}, "type": "mercator"},
            "A mercator target_grid needs dx",
        ),
        (
            {"type": "lat-lon", "nx": 20, "ny": 10, "dx": 0.5, "dy": 0.5},
            "A regional lat-lon target_grid needs ref_lat, ref_lon, or is_regional",
        ),
        (
            {"type": "lat-lon", "nx": 73, "ny": 37, "is_regional": False, "dx": 5},
            "A global lat-lon target_grid takes no dx, since",
        ),
        (
            {"type": "lat-lon", "nx": 73, "ny": 37, "is_regional": False},
            "A global lat-lon target_grid needs stand_lon",
        ),
        ({**LAMBERT, "ref_x": 10}, "ref_x and ref_y must be given together"),
    ],
)
def test_an_invalid_grid_is_refused(grid, message):
    with pytest.raises(ValueError, match=message):
        _mpassit.check_grid(grid)


@pytest.mark.parametrize(
    ("uncovered", "box"),
    [
        ([], (0, 6, 0, 6)),
        ([(0, 2)], (1, 6, 0, 6)),
        ([(5, 2), (5, 3)], (0, 5, 0, 6)),
        ([(2, 0)], (0, 6, 1, 6)),
        ([(2, 5), (3, 5)], (0, 6, 0, 5)),
        # A corner trims the edge that has more of the points out
        ([(0, 0), (1, 0)], (0, 6, 1, 6)),
    ],
)
def test_the_rectangle_has_only_covered_points(uncovered, box):
    covered = np.ones((6, 6), dtype=bool)
    for row, column in uncovered:
        covered[row, column] = False
    assert _mpassit._trim(covered) == box


def test_a_lattice_with_too_few_covered_points_has_no_rectangle():
    covered = np.zeros((6, 6), dtype=bool)
    covered[2, 2] = True
    assert _mpassit._trim(covered) is None


def test_a_regional_mesh_gets_a_lambert_grid_inside_its_interior(tmp_path):
    grid = _mpassit.derive_grid(regional_mesh(tmp_path / "init.nc"))
    assert grid["type"] == "lambert"
    assert grid["dx"] == grid["dy"] == 10000.0
    assert grid["truelat1"] == grid["truelat2"] == pytest.approx(40, abs=0.01)
    assert grid["ref_lat"] == grid["truelat1"]
    assert grid["stand_lon"] == grid["ref_lon"] == pytest.approx(-105, abs=0.01)
    # The grid has the 31 interior cells each way, about the center, and a
    # staggered point more
    assert (grid["nx"], grid["ny"]) == (32, 32)
    assert (grid["ref_x"], grid["ref_y"]) == (16.0, 16.0)
    assert _mpassit.check_grid(grid) == grid


def test_the_grid_is_on_the_sphere_mpassit_uses():
    # MPASSIT places its grid on a sphere of this radius, not MPAS's
    assert _mpassit._EARTH_RADIUS_M == 6370000.0
    x, y = _mpassit._lambert(
        np.radians([40.0]),
        np.radians([-104.0]),
        np.radians(40.0),
        np.radians(-105.0),
    )
    # A degree of longitude, at the center's latitude, on that sphere
    expected = 6370000.0 * math.radians(1.0) * math.cos(math.radians(40.0))
    assert x[0] == pytest.approx(expected, rel=1e-3)
    assert y[0] == pytest.approx(0.0, abs=expected * 0.01)


def test_a_southern_mesh_gets_a_grid_of_the_same_size(tmp_path):
    north = _mpassit.derive_grid(regional_mesh(tmp_path / "north.nc"))
    south = _mpassit.derive_grid(
        regional_mesh(tmp_path / "south.nc", center=(-40.0, 105.0))
    )
    assert south["truelat1"] == pytest.approx(-40, abs=0.01)
    assert south["stand_lon"] == pytest.approx(105, abs=0.01)
    assert (south["nx"], south["ny"]) == (north["nx"], north["ny"])
    assert _mpassit.check_grid(south) == south


def test_a_mesh_near_the_equator_is_refused(tmp_path):
    path = regional_mesh(tmp_path / "init.nc", center=(2.0, 30.0))
    with pytest.raises(ValueError, match="centered at 2.0 degrees latitude, too near"):
        _mpassit.derive_grid(path)


def test_a_mesh_with_a_small_interior_is_refused(tmp_path):
    # One interior cell
    path = regional_mesh(tmp_path / "init.nc", rings=8, cells=17)
    with pytest.raises(ValueError, match="too small for a target grid"):
        _mpassit.derive_grid(path)


@pytest.mark.parametrize(
    ("dc_km", "degrees"), [(480, 4.0), (120, 1.0), (60, 0.5), (30, 0.25), (3, 0.125)]
)
@pytest.mark.parametrize("masked", [False, True])
def test_a_global_mesh_gets_a_global_lat_lon_grid(tmp_path, dc_km, degrees, masked):
    lat = np.array([-45.0, 0.0, 45.0])
    path = write_mesh(
        tmp_path / "init.nc",
        lat,
        np.zeros(3),
        np.zeros(3, dtype=int) if masked else None,
        dc=dc_km * 1000.0,
    )
    grid = _mpassit.derive_grid(path)
    assert grid == {
        "type": "lat-lon",
        "is_regional": False,
        "nx": round(360 / degrees) + 1,
        "ny": round(180 / degrees) + 1,
        "stand_lon": 0.0,
    }


def test_an_unreadable_mesh_is_refused(tmp_path):
    path = tmp_path / "init.nc"
    with Dataset(path, "w") as data:
        data.createDimension("nCells", 1)
        data.createVariable("latCell", "f8", ("nCells",))
    with pytest.raises(ValueError, match="The mesh of .*init.nc cannot be read"):
        _mpassit.derive_grid(str(path))


# uwtools' configuration


@pytest.mark.parametrize("partition", [None, "/mesh/box.graph.info.part.4"])
def test_the_configuration_has_the_files_grid_and_executable(partition):
    files = {
        "grid": "/run/init.nc",
        "history": history(18),
        "diagnostics": diag(18),
        "partition": partition,
    }
    config = _mpassit.config_of(
        LAMBERT, files, "/run/out.nc", "/bin/mpassit", "/run/18"
    )
    namelist = {
        "grid_file_input_grid": "/run/init.nc",
        "hist_file_input_grid": history(18),
        "diag_file_input_grid": diag(18),
        "output_file": "/run/out.nc",
        "interp_diag": True,
        "interp_hist": True,
        "wrf_mod_vars": True,
        "esmf_log": False,
        "target_grid_type": "lambert",
        **{key: value for key, value in LAMBERT.items() if key != "type"},
    }
    if partition is not None:
        namelist["block_decomp_file"] = partition
    assert config == {
        "mpassit": {
            "execution": {"executable": "/bin/mpassit", "mpicmd": "$PARSL_MPI_PREFIX"},
            "namelist": {"update_values": {"config": namelist}},
            "rundir": "/run/18",
        }
    }


def test_the_configuration_is_valid_for_uwtools(tmp_path):
    from uwtools.api.mpassit import MPASSIT

    files = {"grid": "/i.nc", "history": history(18), "diagnostics": diag(18)}
    config = _mpassit.config_of(
        LAMBERT, files, str(tmp_path / "out.nc"), "/bin/mpassit", str(tmp_path / "run")
    )
    import datetime as dt

    driver = MPASSIT(
        cycle=dt.datetime(2024, 6, 1, 12),
        leadtime=dt.timedelta(hours=6),
        config=config,
    )
    # The output file is a path of its own, not in the run directory
    assert driver.output == {"path": tmp_path / "out.nc"}
