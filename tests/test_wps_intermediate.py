# SPDX-License-Identifier: Apache-2.0
"""Tests of reading which fields a WPS intermediate file holds."""

import struct

import pytest

from chiltepin.agents.wps import _intermediate as I


def record(body, order=">"):
    return (
        struct.pack(order + "i", len(body)) + body + struct.pack(order + "i", len(body))
    )


def field(name, level, order=">", nx=3, ny=2):
    """Return the five records of one field, as ungrib writes them."""
    return b"".join(records(name, level, order, nx, ny))


def records(name, level, order=">", nx=3, ny=2):
    """Return the five records of one field, each framed, in a list."""
    header = struct.pack(
        order + "24sf32s9s25s46sfiii",
        b"2024-06-01_12:00:00     ",
        0.0,
        b"NCEP GFS Analysis",
        name.encode().ljust(9),
        b"K",
        b"Temperature",
        level,
        nx,
        ny,
        0,
    )
    projection = struct.pack(order + "8s5f", b"SWCORNER", -90.0, 0.0, 1.0, 1.0, 6371.2)
    wind = struct.pack(order + "i", 1)
    data = struct.pack(order + f"{nx * ny}f", *range(nx * ny))
    return [
        record(part, order)
        for part in (struct.pack(order + "i", 5), header, projection, wind, data)
    ]


def write(path, *parts):
    path.write_bytes(b"".join(parts))
    return str(path)


def test_the_header_is_version_5_s():
    assert I.HEADER_BYTES == 156


@pytest.mark.parametrize("order", [">", "<"])
def test_a_file_s_fields_and_levels(tmp_path, order):
    path = write(
        tmp_path / "FILE:2024-06-01_12",
        field("TT", 100000.0, order),
        field("TT", 85000.0, order),
        field("SOILT000", 200100.0, order),
    )
    assert I.fields(path) == [
        ("TT", 100000.0),
        ("TT", 85000.0),
        ("SOILT000", 200100.0),
    ]
    assert I.summary(path) == {"TT": [100000.0, 85000.0], "SOILT000": [200100.0]}


def test_an_empty_file_is_not_one(tmp_path):
    path = tmp_path / "FILE:2024-06-01_12"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="empty or too short"):
        I.fields(str(path))


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (b"GRIB" + b"x" * 20, "does not start as a WPS intermediate file does"),
        (record(struct.pack(">i", 4)), "not of version 5"),
        (record(struct.pack(">i", 5)) + record(b"short"), "header is not as"),
        (record(struct.pack(">i", 5)), "header is not as"),
        (field("TT", 1.0)[:-40], "ends inside a record"),
        (field("TT", 1.0) + b"\x00\x00", "ends inside a record's length"),
        (b"".join(records("TT", 1.0)[:3]), "ends inside field TT"),
        (
            struct.pack(">i", 4) + struct.pack(">i", 5) + struct.pack(">i", 8),
            "marks differ",
        ),
        (
            struct.pack(">i", 4)
            + struct.pack(">i", 5)
            + struct.pack(">i", 4)
            + struct.pack(">i", -2),
            "negative length",
        ),
    ],
)
def test_a_file_that_is_not_one_is_refused(tmp_path, contents, message):
    path = write(tmp_path / "FILE:x", contents)
    with pytest.raises(ValueError, match=message):
        I.fields(path)
