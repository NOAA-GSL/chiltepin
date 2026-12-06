# SPDX-License-Identifier: Apache-2.0
"""Reading which fields a WPS intermediate file holds, such as ungrib writes.

A WPS intermediate file, version 5, is Fortran unformatted sequential: each
record is framed by its length, before and after, in 4 bytes. Each field is
five records: the version, a header, the projection, whether winds are relative
to the grid, and the data. The header has the field's name and level, which is
all that is read here, so a file of any size is read quickly. ungrib writes
big-endian files, but either order is read. It imports only the standard
library.
"""

import struct
from typing import BinaryIO, Dict, List, Optional, Tuple

VERSION = 5
# The header: hdate, xfcst, map_source, field, units, desc, xlvl, nx, ny, iproj
_HEADER = "24s f 32s 9s 25s 46s f i i i"
HEADER_BYTES = struct.calcsize("=" + _HEADER.replace(" ", ""))
# The records of each field
RECORDS_PER_FIELD = 5


def _record(stream: BinaryIO, order: str) -> Optional[bytes]:
    """Return the next record's bytes, or None at the end of the file.

    Raises
    ------
    ValueError
        If the file ends inside a record, or a record's length marks differ.
    """
    head = stream.read(4)
    if not head:
        return None
    if len(head) < 4:
        raise ValueError("the file ends inside a record's length")
    (length,) = struct.unpack(order + "i", head)
    if length < 0:
        raise ValueError(f"a record has a negative length, {length}")
    body = stream.read(length)
    tail = stream.read(4)
    if len(body) < length or len(tail) < 4:
        raise ValueError("the file ends inside a record")
    if struct.unpack(order + "i", tail)[0] != length:
        raise ValueError("a record's length marks differ")
    return body


def _byte_order(stream: BinaryIO) -> str:
    """Return the file's byte order, from its first record, a 4-byte version."""
    head = stream.read(4)
    stream.seek(0)
    if len(head) < 4:
        raise ValueError("the file is empty or too short to be an intermediate file")
    for order in (">", "<"):
        if struct.unpack(order + "i", head)[0] == 4:
            return order
    raise ValueError("the file does not start as a WPS intermediate file does")


def fields(path: str) -> List[Tuple[str, float]]:
    """Return each field's name and level, in the order the file holds them.

    The level is ungrib's: a pressure in Pa, 200100 for the surface, 201300
    for sea level, or a model level's number.

    Raises
    ------
    ValueError
        If the file is not a version 5 WPS intermediate file.
    """
    found = []
    with open(path, "rb") as stream:
        order = _byte_order(stream)
        while True:
            version = _record(stream, order)
            if version is None:
                return found
            if len(version) != 4 or struct.unpack(order + "i", version)[0] != VERSION:
                raise ValueError(f"a field is not of version {VERSION}")
            header = _record(stream, order)
            if header is None or len(header) != HEADER_BYTES:
                raise ValueError("a field's header is not as version 5's is")
            values = struct.unpack(order + _HEADER.replace(" ", ""), header)
            # Fortran pads the name with spaces, and C with NULs
            name = values[3].decode("ascii", "replace").strip("\x00 ")
            found.append((name, float(values[6])))
            for _ in range(RECORDS_PER_FIELD - 2):
                if _record(stream, order) is None:
                    raise ValueError(f"the file ends inside field {name}")


def summary(path: str) -> Dict[str, List[float]]:
    """Return a file's fields by name, each with its levels, in order."""
    levels: Dict[str, List[float]] = {}
    for name, level in fields(path):
        levels.setdefault(name, []).append(level)
    return levels
