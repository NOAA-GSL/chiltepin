# SPDX-License-Identifier: Apache-2.0
"""A JSON record of a run's steps, for tools to read.

A ``Manifest`` records what a run was asked to do, its state, and each step's
state, the steps it needed, its arguments, and its result or error, and
writes them to a JSON file whenever they change. A manifest is ``pending``,
and writes nothing, until its run starts, which ``start()`` or the first
step's record marks. It knows nothing of any model or agent.
"""

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, Union


def now() -> str:
    """Return the current time, as the manifest records it."""
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Manifest:
    """The record of a run's steps, written to ``path`` as they change.

    Parameters
    ----------
    path : str or Path
        The JSON file to write
    spec : dict
        What the run was asked to do
    """

    def __init__(self, path: Union[str, Path], spec: Dict[str, Any]):
        self.path = Path(path)
        self.content: Dict[str, Any] = {
            "spec": spec,
            "state": "pending",
            "steps": {},
        }

    def start(self) -> None:
        """Mark the run started, now, and write the manifest, unless it has started."""
        if self.content["state"] == "pending":
            self.content.update(state="running", started=now())
            self.write()

    def write(self) -> None:
        """Write the manifest, as it is now."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.content, indent=2, default=str) + "\n")

    def record(self, name: str, state: str, **details: Any) -> None:
        """Record a step's new state, and what came with it, and write the manifest.

        A step that starts or ends records when it did, as ``started`` or
        ``finished``. The first record starts the run, if ``start()`` has not.

        Parameters
        ----------
        name : str
            The step's name
        state : str
            Its new state: ``waiting``, ``running``, ``done``, ``failed``,
            ``skipped`` or ``cancelled``
        **details
            What came with it, such as its ``needs``, ``arguments``, ``result``
            or ``error``, which are added to its record
        """
        self.start()
        entry = self.content["steps"].setdefault(name, {})
        entry.update(state=state, **details)
        if state == "running":
            entry["started"] = now()
        elif state != "waiting":
            entry["finished"] = now()
        self.write()

    def finish(self, state: str) -> Dict[str, Any]:
        """Record the run's end, write the manifest, and return its content.

        Parameters
        ----------
        state : str
            How the run ended: ``done``, ``failed`` or ``cancelled``

        Returns
        -------
        dict
            The manifest's content
        """
        self.content.update(state=state, finished=now())
        self.write()
        return self.content
