# SPDX-License-Identifier: Apache-2.0
"""Check that a platform's resources run tasks through its endpoint, from anywhere.

Runs a task on each of the platform's service, compute and mpi resources, from
the machine this runs on, through their Globus Compute endpoint:

- service: the host, Python's and chiltepin's versions, and access to GFS on
  AWS, which the service resource downloads from
- compute: the host, its cores, the MPI Fortran compiler the modules give, the
  mpiexec first on PATH, and a build of an MPI hello world with mpicc
- mpi: the hello world on 2 nodes of 2 ranks, and on 1 of 4, whose ranks sum
  their numbers, so they talk to each other

Each task writes what it found under ROOT/runs/check, on the platform, and a
last service task reads it back.

Usage::

    python check_endpoint.py PLATFORM [--root ROOT]

ROOT is where real-cases is on the platform, by default
/scratch1/chiltepin/real-cases. Needs ``chiltepin login`` first, and the same
Python minor version here as the endpoint's.
"""

import argparse
import sys
from pathlib import Path

import chiltepin.configure
from chiltepin import Workflow
from chiltepin.tasks import bash_task, python_task


@bash_task
def check_service(out: str) -> str:
    return f"""
    mkdir -p "$(dirname {out})"
    {{
    echo "host: $(hostname)"
    echo "python: $(python3 -c 'import sys; print(sys.executable, sys.version.split()[0])')"
    echo "chiltepin: $(python3 -c 'import chiltepin, os; print(os.path.dirname(chiltepin.__file__))' 2>&1)"
    echo "GFS on AWS: $(curl -s -o /dev/null -m 20 -w '%{{http_code}}' https://noaa-gfs-bdp-pds.s3.amazonaws.com/)"
    }} > {out} 2>&1
    """


@bash_task
def check_compute(root: str, out: str) -> str:
    return f"""
    mkdir -p {root}/runs/check
    cd {root}/runs/check
    {{
    echo "host: $(hostname), cores: $(nproc)"
    echo "MPIF90: ${{MPIF90:-not set}}"
    echo "mpiexec: $(command -v mpiexec)"
    echo "mpicc: $(command -v mpicc)"
    mpicc -o hello {root}/mpitest/hello.c && echo "hello built"
    }} > {out} 2>&1
    """


@bash_task
def check_mpi(root: str, out: str) -> str:
    return f"""
    cd {root}/runs/check
    {{
    echo "prefix: $PARSL_MPI_PREFIX"
    timeout 300 $PARSL_MPI_PREFIX ./hello
    echo "exit $?"
    }} > {out} 2>&1
    """


@python_task
def read(paths: list[str]) -> str:
    from pathlib import Path

    return "\n".join(
        f"== {path}\n{Path(path).read_text() if Path(path).is_file() else '(not written)'}"
        for path in paths
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("platform", type=Path)
    parser.add_argument("--root", default="/scratch1/chiltepin/real-cases")
    args = parser.parse_args()
    platform = chiltepin.configure.parse_file(str(args.platform))
    check = f"{args.root}/runs/check"
    outs = {
        "service": f"{check}/service.txt",
        "compute": f"{check}/compute.txt",
        "mpi-2x2": f"{check}/mpi-2x2.txt",
        "mpi-1x4": f"{check}/mpi-1x4.txt",
    }
    here = Path(__file__).resolve().parent / "runs" / "check-runinfo"
    with Workflow(platform, include=["service", "compute", "mpi"], run_dir=str(here)):
        failed = []

        def wait(name, future):
            try:
                code = future.result()
                print(f"{name}: exit {code}", flush=True)
            except Exception as e:
                failed.append(name)
                print(f"{name}: failed: {type(e).__name__}: {e}", flush=True)

        print("Running a task on service", flush=True)
        wait("service", check_service(outs["service"], executor=["service"]))
        print("Running a task on compute, which starts a Slurm job", flush=True)
        wait("compute", check_compute(args.root, outs["compute"], executor=["compute"]))
        print("Running the hello world on mpi", flush=True)
        for name, nodes, per_node in (("mpi-2x2", 2, 2), ("mpi-1x4", 1, 4)):
            wait(
                name,
                check_mpi(
                    args.root,
                    outs[name],
                    executor=["mpi"],
                    chiltepin_task_geometry={
                        "num_nodes": nodes,
                        "num_ranks": nodes * per_node,
                        "ranks_per_node": per_node,
                    },
                ),
            )
        print(read(list(outs.values()), executor=["service"]).result(), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
