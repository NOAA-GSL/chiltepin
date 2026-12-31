# SPDX-License-Identifier: Apache-2.0
"""Run an MPI hello world through Parsl with the mpiexec wrapper, as the agents run MPI.

Uses the tests' docker cluster configuration, with its mpi resource's launcher
set to mpiexec and the wrapper first on PATH, as the AWS configuration does.
Builds hello.c with spack-stack's Open MPI, and writes to runs/mpitest. Run it
from the docker cluster's frontend, with chiltepin's Python:

    python mpitest/test_wrapper.py
"""

import subprocess
import sys
from pathlib import Path

import chiltepin.configure
from chiltepin import Workflow
from chiltepin.tasks import bash_task

source = Path(__file__).parent.resolve()
cases = source.parent
here = cases / "runs" / "mpitest"
here.mkdir(parents=True, exist_ok=True)
wrapper = cases / "bin"
config = chiltepin.configure.parse_file(str(cases.parent / "tests/configs/docker.yaml"))
subprocess.run(
    [
        "bash",
        "-c",
        "source /usr/lmod/lmod/init/bash; "
        "module use /opt/spack-stack/envs/unified-env/modules/Core; "
        "module load stack-gcc stack-openmpi; "
        f"mpicc -o {here / 'hello'} {source / 'hello.c'}",
    ],
    check=True,
)
config["mpi"] = dict(config["mpi"])
config["mpi"]["mpi_launcher"] = "mpiexec"
config["mpi"]["environment"] = [
    *config["mpi"]["environment"],
    f"export PATH={wrapper}:$PATH",
]


@bash_task
def hello(directory):
    return f"""
    cd {directory}
    echo "prefix: $PARSL_MPI_PREFIX"
    echo "mpiexec: $(command -v mpiexec)"
    timeout 120 $PARSL_MPI_PREFIX ./hello
    """


with Workflow(config, include=["mpi"], run_dir=str(here / "runinfo")):
    for nodes, per_node in ((2, 2), (1, 3)):
        out = here / f"hello-{nodes}x{per_node}.out"
        future = hello(
            str(here),
            executor=["mpi"],
            stdout=str(out),
            stderr=str(here / f"hello-{nodes}x{per_node}.err"),
            chiltepin_task_geometry={
                "num_nodes": nodes,
                "num_ranks": nodes * per_node,
                "ranks_per_node": per_node,
            },
        )
        code = future.result()
        print(f"== {nodes} nodes x {per_node} ranks, exit {code}")
        print(out.read_text())
sys.exit(0)
