# SPDX-License-Identifier: Apache-2.0
"""Running the steps of an experiment through other agents, and recording them.

An experiment agent calls the actions of other agents, through their handles,
one step after another. A ``Manifest`` records each step's arguments, its
result or its error, and the experiment's state, and writes them to a JSON file
after every change, so the file shows how far an experiment got. It knows
nothing of any model, so experiments of any agents can use it.
"""

import asyncio
import datetime as dt
import json
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Tuple

# A step: its name, the action to call and the action's arguments
Step = Tuple[str, Callable[..., Awaitable[Any]], Tuple[Any, ...]]


def _now() -> str:
    """Return the current time, as the manifest records it."""
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


class Manifest:
    """The record of an experiment's steps, written to ``path`` as it runs.

    Parameters
    ----------
    path : str or Path
        The JSON file to write
    spec : dict
        What the experiment was asked to do, as its agent checked it
    """

    def __init__(self, path: Any, spec: Dict[str, Any]):
        self.path = Path(path)
        self.content: Dict[str, Any] = {
            "spec": spec,
            "state": "running",
            "started": _now(),
            "steps": {},
        }

    def write(self) -> None:
        """Write the manifest, as it is now."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.content, indent=2, default=str) + "\n")

    def finish(self) -> Dict[str, Any]:
        """Mark the experiment done, write the manifest, and return it."""
        self.content.update(state="done", finished=_now())
        self.write()
        return self.content

    async def step(
        self, name: str, action: Callable[..., Awaitable[Any]], *args: Any
    ) -> Any:
        """Call an action of another agent as a step, and return its result.

        Raises
        ------
        RuntimeError
            If the action raises, as ``"The <name> step failed: ..."``. The
            manifest records the error, and the experiment as failed.
        """
        entry: Dict[str, Any] = {
            "state": "running",
            "arguments": list(args),
            "started": _now(),
        }
        self.content["steps"][name] = entry
        self.write()
        try:
            result = await action(*args)
        except asyncio.CancelledError:
            entry.update(state="cancelled", finished=_now())
            self.content.update(state="cancelled", finished=_now())
            self.write()
            raise
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
            entry.update(state="failed", error=error, finished=_now())
            self.content.update(state="failed", finished=_now())
            self.write()
            raise RuntimeError(f"The {name} step failed: {error}") from e
        entry.update(state="done", result=result, finished=_now())
        self.write()
        return result

    async def together(self, *steps: Step) -> List[Any]:
        """Run steps at the same time, and return their results in order.

        Every step runs to its end, even if another fails, so the manifest
        records all of them, and then the failure of the first of the steps,
        in the order given, that failed is raised.

        Raises
        ------
        RuntimeError
            If a step fails, as ``step()`` raises it.
        """
        results = await asyncio.gather(
            *(self.step(name, action, *args) for name, action, args in steps),
            return_exceptions=True,
        )
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return list(results)
