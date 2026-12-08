# AGENTS.md

Guidance for anyone, human or coding agent, changing this repository. It
records the checks CI runs, the conventions the code follows, and how work is
planned, reviewed and merged. The user-facing documentation is in `docs/` and
at https://chiltepin.readthedocs.io.

## The project

Chiltepin runs federated numerical weather prediction workflows on HPC
systems. It builds on Parsl and Globus Compute for tasks, Globus for data
transfer, and Academy for agents.

- `src/chiltepin/`: the package. `tasks.py` has the `python_task`, `bash_task`
  and `join_task` decorators, `configure.py` turns a YAML configuration into
  Parsl executors, `workflow.py` runs them, `data.py` moves data with Globus,
  `endpoint.py` manages Globus Compute endpoints, and `experiment.py` names
  the paths of an experiment directory, which a workflow's agents share.
  `cli.py` is the `chiltepin` command.
- `src/chiltepin/agents/`: the agent decorators (`chiltepin_agent`,
  `agent_action`, `agent_loop`) and the built-in agents, one subpackage per
  purpose, such as `agents/mpas/` for MPAS meshes and models, `agents/data/` for
  the input data of model runs, and `agents/wps/` for WPS's ungrib.
- `tests/`: pytest tests, with platform configurations in `tests/configs/`.
- `docs/`: the Sphinx documentation, built on Read the Docs.
- `docker/`: the Slurm cluster in containers that CI and local testing use.

## Setup

```bash
python -m venv .chiltepin
source .chiltepin/bin/activate
pip install -e ".[test]"
```

The `test` extra includes the `mpas` and `llm` extras. The `docs` extra,
`pip install -e ".[docs]"`, installs the pinned Sphinx the docs are built with.

## Checks every change must pass

CI runs these on every pull request. Run them before asking for a review.

- **Lint and format:** `ruff check` and `ruff format --check`, with the ruff
  version pinned in `pyproject.toml` (currently 0.15.4). Run them on tracked
  files only, so local scratch files don't fail the check:
  `ruff check $(git ls-files '*.py') && ruff format --check $(git ls-files '*.py')`.
- **Docs:** `cd docs && sphinx-build -W --keep-going -b html . _build/html`.
  Warnings are errors. CI builds them on Python 3.11.
- **Tests and coverage:** coverage of `src/chiltepin` must be 100%
  (`fail_under = 100` in `pyproject.toml`). CI measures it over the whole
  suite on the Docker Slurm cluster, so code that only real runs reach still
  needs a test that reaches it. Use `# pragma: no cover` only for code that
  coverage cannot measure, such as code that runs in a launched agent's own
  process, and say why where it isn't obvious.
- **Python versions:** the code must run on Python 3.11 to 3.13 (ruff targets
  `py311`). CI tests all three on amd64, and 3.13 on arm64. Python 3.14 waits
  on Globus Compute, whose SDK pins `dill==0.3.9`, which cannot serialize
  Parsl's tasks on 3.14.

## Tests

- `pytest` without `--config` runs the tests that need no cluster. Tests that
  need one skip.
- `pytest --config=tests/configs/<platform>.yaml` runs the rest, where
  `<platform>` is `docker`, `hera`, `hercules` or `ursa`. Tests that use
  Globus need `chiltepin login` first.
- Test files are named `test_<module>.py`, or `test_<agent>_<topic>.py` for an
  agent, such as `test_mpas_mesh_plot.py`. Keep fast tests, with programs,
  downloads and models stood in, apart from the tests that run the real tools,
  and list both kinds in `docs/testing.rst`.
- pytest's `basetemp` is `tests/tmp`, on the shared filesystem, because Slurm
  nodes must read what the tests write. Anything a Slurm job or Parsl worker
  reads must not be under `/tmp`, which is local to each node.
- Tests that call an LLM run only when `CHILTEPIN_TEST_LLM_ENV` names a file of
  settings for the `service` resource. CI uses a local Ollama model started
  with `.github/scripts/start-ollama.sh`, as `docs/testing.rst` describes.
  Stop it when you are done.
- After real runs, check that no Parsl workers, interchanges or model servers
  are left running.

## Code conventions

- Every Python file starts with `# SPDX-License-Identifier: Apache-2.0` and a
  module docstring.
- Docstrings use the numpydoc sections (`Parameters`, `Returns`, `Raises`).
  Public functions and actions document every exception they raise.
- Docs, docstrings and comments use plain sentences, one idea each, with the
  facts (numbers, names, paths) rather than impressions.
- Declare every package that the code or the tests import directly in
  `pyproject.toml`, even if another dependency already brings it in. A
  dependency that only one agent needs goes in that agent's optional extra,
  such as `mpas`, with a comment saying where it must be installed.
- Modules that the agent process imports import only the standard library and
  chiltepin's own dependencies at the top. Import an extra's packages inside
  the task that uses them.
- Validate input at the boundary, before any resource check, install or
  download, and raise `ValueError` for anything invalid, including unknown
  keys.
- Never put credentials in code, configuration, logs or test output. Read them
  from the environment or from a file the user names.

## Building agents

The MPAS mesh agent (`src/chiltepin/agents/mpas/mesh.py`) is the reference.
New agents follow its patterns unless there is a reason not to.

- A `_<Name>Behavior` class holds the validation, installs, tasks and actions,
  and a `@chiltepin_agent()` class built on it is the deployable agent.
  Actions are `@agent_action` methods.
- Work runs on named resources from the user's configuration, never in the
  agent process. The mesh agent uses `service` for downloads, git clones and
  model calls, `compute` for builds and anything that reads large files, and
  `mpi` for MPI programs. Check that the resources a request needs are
  defined before doing anything.
- Exceptions raised in a task do not reach the agent as they were raised.
  Tasks return `{"error": ...}` for failures the agent must report, and the
  agent raises from that.
- A tool is installed once in `work_dir`, with an `.installed` marker written
  last, which records what was built and is checked on every call.
- Outputs are built in a temporary directory beside their final place and
  renamed into it when complete, so a failure leaves nothing half-made.
- A finished output writes a record last. A later request reuses the output
  only if the record matches it, and `overwrite=True` replaces it.
- Each agent has a page in `docs/built_in_agents/`, an API page in
  `docs/api/agents/`, and its tests listed in `docs/testing.rst`.

## How work is done

- **Branches and pull requests:** one branch and one pull request per piece of
  work, cut from an up-to-date `main`. Keep them small.
- **Pushes:** a human always does the pushes.
- **Commits:** small and separate, with messages in plain sentences: a short
  summary line, then what changed and why.
- **Changelog:** add a line to `## [Unreleased]` in `CHANGELOG.md` for every
  user-visible change. An unreleased feature's own fixes before its first
  release are not listed separately.
- **Design first:** for a large feature, write a short design with the open
  decisions and the options for each, and agree on them before writing code.
  Design plans are not committed. Document the feature's final behavior and
  usage in `docs/` as it is built.
- **Review:** get an independent review of substantial changes before the
  pull request, and fix what it confirms. Small or docs-only changes don't
  need one.
- **Destructive actions:** ask before deleting data, force-pushing, or
  removing anything outside the repository's tracked files.
- **Fallbacks over refusals:** a reasonable request should produce a result.
  When what was asked for can't be made as asked, fall back to the closest
  thing that can, and report the fallback in the result. Refuse only when the
  request unambiguously asks for something that cannot work, and then say
  what to change. Never fall back silently.
