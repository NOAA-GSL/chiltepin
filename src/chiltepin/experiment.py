# SPDX-License-Identifier: Apache-2.0
"""The layout of an experiment directory, which a workflow's agents share.

An experiment directory holds everything one experiment makes, so it is
self-contained and keeps its provenance: the tools it built, its meshes, and,
for each cycle, a directory of each step's work::

    <experiment>/
      tools/                 tools built for the experiment, such as WPS
      meshes/                its meshes
      <yyyymmddhh>/          a cycle
        ics/, lbcs/          its input data
        input_data.json      the input data's manifest
        ungrib/              a step's directory, named by the workflow

``Experiment`` only names these paths, and makes none of them. Agents take
paths in their requests, so they work outside an experiment too. A workflow
gives them the experiment's paths. The steps' names are the workflow's to
choose, since each modeling system has its own.
"""

import datetime as dt
import os
from pathlib import Path
from typing import Union

_CYCLE_FORMAT = "%Y%m%d%H"


class Experiment:
    """The paths of an experiment directory.

    Parameters
    ----------
    root : str or Path
        The experiment's directory. A relative path, or one starting with
        ``~``, is made absolute.
    """

    def __init__(self, root: Union[str, Path]):
        self.root = Path(os.path.abspath(Path(root).expanduser()))

    def __repr__(self) -> str:
        return f"Experiment({str(self.root)!r})"

    @property
    def tools(self) -> Path:
        """Where the experiment's tools are built, each in a directory of its own."""
        return self.root / "tools"

    @property
    def meshes(self) -> Path:
        """Where the experiment's meshes are kept."""
        return self.root / "meshes"

    def cycle(self, cycle: Union[str, dt.datetime]) -> Path:
        """Return a cycle's directory, named ``YYYYMMDDHH``.

        Parameters
        ----------
        cycle : str or datetime
            The cycle, as ``YYYYMMDDHH`` or a time

        Raises
        ------
        ValueError
            If ``cycle`` is not a time or ``YYYYMMDDHH``.
        """
        if isinstance(cycle, dt.datetime):
            return self.root / cycle.strftime(_CYCLE_FORMAT)
        if not (isinstance(cycle, str) and len(cycle) == 10 and cycle.isdigit()):
            raise ValueError(f"A cycle is a time or YYYYMMDDHH, not {cycle!r}")
        try:
            dt.datetime.strptime(cycle, _CYCLE_FORMAT)
        except ValueError:
            raise ValueError(
                f"{cycle!r} is not a real time written as YYYYMMDDHH"
            ) from None
        return self.root / cycle

    def step(self, cycle: Union[str, dt.datetime], name: str) -> Path:
        """Return the directory of a step of a cycle, such as ``ungrib``.

        Raises
        ------
        ValueError
            If ``cycle`` is not one, as ``cycle()`` raises, or ``name`` is not
            a plain directory name.
        """
        if (
            not isinstance(name, str)
            or not name
            or name in (".", "..")
            or "/" in name
            or "\x00" in name
        ):
            raise ValueError(f"A step's name is a plain directory name, not {name!r}")
        return self.cycle(cycle) / name

    def input_data(self, cycle: Union[str, dt.datetime]) -> Path:
        """Return the manifest of a cycle's input data, as the input data agent writes it."""
        return self.cycle(cycle) / "input_data.json"
