#!/bin/sh
# Launch exactly one KernelBench Harbor trial (concurrency 1, GPU 0) with the frozen agent state.
#
#   run_trial.sh <job-name> <package-dir> <task-slug> <state-tar> [extra harbor args...]
#
# The flags are the experiment's fixed runtime configuration; only the job name, task and
# frozen State change between trials.
set -eu

JOB="$1"; PKG="$2"; TASK="$3"; STATE="$4"; shift 4

REPO=/home/pangy/workspace/repos/kernelbench
ADAPTER_DIR=/home/pangy/workspace/repos/penguin-harness-benchmark/agents
RESULTS=/home/pangy/workspace/jobs/exp11_official_skillopt/results
PENGUIN_HOME_DIR=/home/pangy/workspace/jobs/exp11_official_skillopt/penguin_home
BUNDLE=/home/pangy/workspace/cache/bundles/penguin-0.2.20-linux-x64.tar.gz

export PYTHONPATH="$REPO/adapters:$ADAPTER_DIR"
cd "$REPO"

exec /home/pangy/.local/bin/harbor run \
  -p "$PKG/tasks" \
  -i "$TASK" \
  -a penguin_agent:PenguinAgent \
  -m penguin-go/deepseek-flash \
  --extra-docker-compose "$REPO/docker/gpu-compose.yaml" \
  --ak penguin_version=0.2.20 \
  --ak thinking=max \
  --ak run_timeout=15m \
  --ak max_turns=14 \
  --ak install_bundle="$BUNDLE" \
  --ak host_penguin_home="$PENGUIN_HOME_DIR" \
  --ak agent_state_tar="$STATE" \
  --ak "prompt_template_path=$RESULTS/training/reader_prompt.j2" \
  -k 1 \
  -n 1 \
  --job-name "$JOB" \
  -o "$RESULTS/harbor_jobs" \
  -y "$@"
