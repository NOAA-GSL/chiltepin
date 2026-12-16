#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
#
# Start a local model for the prompt tests of the MPAS mesh agent and the input
# data agent, on the Slurm cluster's frontend, where the compute nodes running
# the agents' tasks can reach it. No credentials are needed.
#
# usage: start-ollama.sh DIR MODEL VERSION SHA256 [PYTHON [REASONING]]
#
#   DIR        where Ollama, its models and its logs are kept, on the home
#              volume every node shares
#   MODEL      the Ollama model to test with, such as gpt-oss:20b
#   VERSION    the Ollama release, such as 0.40.16
#   SHA256     that release's checksum for ollama-linux-amd64.tar.zst
#   PYTHON     optionally, a Python with chiltepin[llm], which reads a first
#              prompt as each agent does
#   REASONING  the reasoning effort it reads it with, as the test does, by
#              default none
#
# The model is copied as "chiltepin-test" at temperature 0, so its answers
# repeat, and with a context of 8192 tokens, since a long prompt and answer of
# gpt-oss:20b came within 170 of the default 4096. It is loaded before the
# test, which then needs no time to load it.
# With PYTHON, a prompt is read as each agent reads one, so each agent's
# instructions, which its prompts start with, are already processed and kept
# by Ollama, and its test's first prompt is not slower than its timeout. Ollama
# keeps them in a slot each, and answers a prompt from the slot that starts as
# it does, so neither agent's prompts throw the other's away.
# DIR/ollama.env sets OLLAMA_API_BASE for the tasks that call it.
set -euo pipefail

dir=$1
model=$2
version=$3
sha256=$4
python=${5:-}
reasoning=${6:-none}
api="localhost:11434"

mkdir -p "$dir"
cd "$dir"
if [ ! -x bin/ollama ]; then
    curl -fsSL --retry 5 --retry-all-errors -o ollama.tar.zst \
        "https://github.com/ollama/ollama/releases/download/v${version}/ollama-linux-amd64.tar.zst"
    echo "${sha256}  ollama.tar.zst" | sha256sum -c -
    tar --use-compress-program=zstd -xf ollama.tar.zst
    rm ollama.tar.zst
fi

# Listen on every interface, so the compute nodes reach the frontend. Two
# slots, one for each agent's instructions, with the model kept loaded until
# the server stops.
OLLAMA_MODELS="$dir/models" OLLAMA_HOST=0.0.0.0:11434 OLLAMA_NUM_PARALLEL=2 \
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 \
    setsid nohup bin/ollama serve > serve.log 2>&1 < /dev/null &
for _ in $(seq 60); do
    if curl -sf "$api/api/version" > /dev/null; then
        break
    fi
    sleep 1
done
curl -sf "$api/api/version"
echo

OLLAMA_HOST="$api" bin/ollama pull "$model"
printf 'FROM %s\nPARAMETER temperature 0\nPARAMETER num_ctx 8192\n' "$model" > Modelfile
OLLAMA_HOST="$api" bin/ollama create chiltepin-test -f Modelfile
start=$SECONDS
curl -sf "$api/api/generate" \
    -d '{"model": "chiltepin-test", "prompt": "Hi", "stream": false, "options": {"num_predict": 1}}' \
    > /dev/null
echo "Loaded the model in $((SECONDS - start)) s"
if [ -n "$python" ]; then
    # A failure here is not the tests', which report their own
    start=$SECONDS
    if OLLAMA_API_BASE="http://$api" "$python" -c '
import sys
from chiltepin.agents.mpas._mesh_prompt import ask
reasoning = None if sys.argv[1] == "default" else sys.argv[1]
print(ask("A global 120 km mesh", "ollama_chat/chiltepin-test", timeout=1800,
          reasoning_effort=reasoning).model_dump_json())
' "$reasoning"; then
        echo "Read a first mesh prompt in $((SECONDS - start)) s"
    else
        echo "Reading a first mesh prompt failed after $((SECONDS - start)) s" >&2
    fi
    start=$SECONDS
    if OLLAMA_API_BASE="http://$api" "$python" -c '
import sys
from chiltepin.agents.data import _prompt
_prompt.TIMEOUT = 1800
reasoning = None if sys.argv[1] == "default" else sys.argv[1]
print(_prompt.read("GFS for a global run at 12Z yesterday",
                   "ollama_chat/chiltepin-test", reasoning))
' "$reasoning"; then
        echo "Read a first input data prompt in $((SECONDS - start)) s"
    else
        echo "Reading a first input data prompt failed after $((SECONDS - start)) s" >&2
    fi
fi

echo "export OLLAMA_API_BASE=http://$(hostname):11434" > ollama.env
echo "Wrote $dir/ollama.env"
