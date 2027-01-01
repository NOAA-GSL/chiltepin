# Real cases

End-to-end MPAS runs on real domains, through Chiltepin's built-in agents: a
mesh, GFS data, WPS, the MPAS model, MPASSIT, UPP, and pygraf's maps of every
output time.

- `run_case.py`: launches the agents with a platform's resources and runs a
  case's experiment. Running it again reuses every step done, so a run that
  fails or is stopped goes on from where it ended.
- `cases/conus-12km.yaml`: a 48 hour forecast on a 12 km mesh over the
  contiguous US (about 167,000 cells), with the `mesoscale_reference` suite
  (WSM6), hourly output and maps, for nodes of 96 cores.
- `cases/conus-rehearsal-aws.yaml`: the same domain and physics at 60 km for
  6 hours (about 6,700 cells), to rehearse on AWS, with its GEOG data where
  the 12 km case reads it.
- `cases/conus-rehearsal.yaml`: the same rehearsal on the tests' docker
  cluster.
- `cases/helene-prompt.yaml` and `cases/boris-prompt.yaml`: experiments from
  prompts, Hurricane Helene over the contiguous US and Storm Boris over central
  Europe, each on a 12 km mesh. The experiment agent's `spec_from_prompt`
  reads the mesh and the times from the prompt with Claude Sonnet on Bedrock,
  makes the mesh, and works out the forecast's ranks from its cells, a rank
  for each 1000. The case's template gives the rest. `run_case.py` prints the
  spec, saves it as `runs/<case>-controller/spec.yaml`, and runs it, in
  `runs/prompts/<the mesh's name>`.
- `platforms/aws-pcluster.yaml`: AWS ParallelCluster with spack-stack, with
  every resource's tasks going through the Globus Compute endpoint
  `chiltepin` on the head node, and the agents running there too. Its
  `compute` queue has c8i.48xlarge nodes (96 physical cores), for the builds,
  the maps, the forecast and the conditions. Its `compute-small` queue has
  c8i.8xlarge nodes (16 cores), for MPASSIT's and UPP's runs, one node each,
  as its `agent_resources` puts them, since Parsl gives each MPI run whole
  nodes. Its MPI runs use Open MPI's `mpiexec`, through `bin/mpiexec`, since
  its Slurm has no PMIx plugin for `srun`.
- `bin/mpiexec`: turns the MPICH flags of Parsl's `mpiexec` launcher into
  Open MPI's, and runs the next `mpiexec` on `PATH`. A stopgap until the
  cluster's Slurm has PMIx, or chiltepin has an Open MPI launcher.
- `mpitest/test_wrapper.py`: runs an MPI hello world through the wrapper with
  Parsl, on the tests' docker cluster.

Each case's experiment goes in `runs/<case>`, which git ignores, with its tools
built in `tools`, the mesh in `meshes`, and the cycle's steps in `<cycle>`. The
maps are in `<cycle>/plots`, named as pygraf names them, such as
`temp_2m_f006.png`. `<cycle>/experiment.log` logs each step as it runs, and
`<cycle>/experiment.json` records them.

## Running on AWS

On the head node, with chiltepin installed with its extras in a Python every
node can run, on `/scratch1`, `chiltepin login` done, and the endpoint started
with that Python:

```bash
cd /scratch1/chiltepin/real-cases
pip install -e "..[mpas,plots]"
python run_case.py platforms/aws-pcluster.yaml cases/conus-rehearsal-aws.yaml
python run_case.py platforms/aws-pcluster.yaml cases/conus-12km.yaml
```

From another machine, with the same Python version, chiltepin and `chiltepin
login`, the agents run on the head node through the endpoint, and `--root`
says where `real-cases` is there:

```bash
python run_case.py platforms/aws-pcluster.yaml cases/conus-12km.yaml --root /scratch1/chiltepin/real-cases
python check_endpoint.py platforms/aws-pcluster.yaml
```

A case of a prompt runs the same way. `--spec-only` stops once the spec and
the mesh are made, to look at the spec first, and `--prompt` runs another
prompt with the case's template:

```bash
python run_case.py platforms/aws-pcluster.yaml cases/boris-prompt.yaml --root /scratch1/chiltepin/real-cases --spec-only
python run_case.py platforms/aws-pcluster.yaml cases/boris-prompt.yaml --root /scratch1/chiltepin/real-cases
```

The platform's `prompt_environment` sources `/scratch1/secrets/bedrock.env`,
which sets `AWS_BEARER_TOKEN_BEDROCK` and `AWS_REGION_NAME`, for the mesh and
input data agents' `service` resources only. Keep it readable by the
cluster's user only (`chmod 600`). The agents' Python needs chiltepin's
`llm` extra.

`check_endpoint.py` runs a task on each resource, and an MPI hello world on
2 nodes and on 1, to check the endpoint before a case.

The rehearsal takes about half an hour once the tools are built, and the GEOG
data, about 30 GB, is downloaded to `/scratch1/geog` the first time.

## Running on the docker cluster

```bash
python run_case.py ../tests/configs/docker.yaml cases/conus-rehearsal.yaml
python mpitest/test_wrapper.py
```

## Settings to check for a cluster

- The case's ranks, and the agents' `ranks_per_node`, for the mpi queue's
  nodes. The forecast's ranks are the most of any step, and its mesh is
  partitioned for them when it is made, so changing them later makes new
  partitions.
- The platform's `max_mpi_apps`: MPASSIT and UPP run one MPI run per output
  time, 49 for the 48 hour case, as many at once as it allows.
- Disk: the 12 km case writes about 250 GB, scaled from the rehearsal's files
  by its 25 times the cells: a history file of about 4 GB each hour, 200 GB
  in all, about 12 GB of diagnostics, 37 GB of MPASSIT's files, 7 GB of UPP's
  and 1666 maps. The rehearsal writes 1.5 GB.
- Time: the rehearsal takes about 30 minutes on the docker cluster once the
  tools are built, 10 of them the static step, which runs on one rank.
- If the agents die mid-run, from a lost node or a dropped connection,
  `run_case.py` does not exit. Stop it and its Parsl processes, and run it
  again, which goes on from the last finished step.
