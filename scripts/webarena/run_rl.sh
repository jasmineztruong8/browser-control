#!/usr/bin/env bash
# Conditions B, C, D on WebArena's shopping site: RLOO, GRPO binary, GRPO subgoal, each from the
# mock-shop SFT adapter, trained on webarena_v1.json's train tasks and tested on the pilot's 30
# held-out tasks. Run ON the GPU VM (scripts/gcp/vm.sh webarena-rl starts it in tmux).
#
# Resumable: a condition whose adapter (checkpoints/webarena_<cond>) and test run already exist
# is skipped, so after the VM stops (8-hour limit) `vm.sh start` + `vm.sh webarena-rl` continues.
# A condition interrupted mid-training restarts from the beginning.
# Settings: RL_BUDGET (browser steps per condition, default 5000 as on the mock shop),
#           CONDITIONS (default "rloo grpo_binary grpo_subgoal").
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
if docker info >/dev/null 2>&1; then export DOCKER=docker; else export DOCKER="sudo docker"; fi
export WEBARENA_SHOP_CONTAINER=webarena-shopping
OUT=runs/webarena_rl
mkdir -p "$OUT"
TEST=data/tasks/webarena_pilot.json
log() { echo; echo "== $(date +%H:%M:%S) $*"; }

while tmux has-session -t webarena-train 2>/dev/null; do sleep 60; done  # SFT job first
[[ -f data/tasks/webarena_v1.json ]] || { echo "error: no data/tasks/webarena_v1.json (run webarena-train first)"; exit 1; }

log "Starting the shopping site"
bash scripts/webarena/start_shop.sh | tail -2

for c in ${CONDITIONS:-rloo grpo_binary grpo_subgoal}; do
  name=webarena_$c
  if [[ -f checkpoints/$name/adapter_config.json ]] && ls "$OUT"/*-"${name}_test"/trajectories.jsonl >/dev/null 2>&1; then
    log "Skip $name (done)"; continue
  fi
  log "RL: $name (budget ${RL_BUDGET:-5000} browser steps)"
  $PY -m browser_agent.training.rl --config "experiments/configs/$name.yaml" \
    --set run.output_dir="$OUT" training.max_env_interactions="${RL_BUDGET:-5000}" \
    2>&1 | grep -v "pipe closed" | tee "$OUT/$name.log" | { grep -E "update|val|best|Saved|selected|Error|Traceback" || true; } | tail -60
  log "Test: $name, 30 held-out tasks"
  $PY -m browser_agent.rollout --config experiments/configs/webarena_pilot.yaml --set tasks.path="$TEST" \
    run.output_dir="$OUT" run.name="${name}_test" env.record_video_dir="$OUT/videos_$name" \
    env.block_external_requests=true policy.name=hf policy.temperature=0 \
    policy.adapter_path="checkpoints/$name" 2>&1 | grep -v "pipe closed" | tail -4
done

log "Report"
$PY scripts/webarena/pilot_report.py "$OUT"
head -30 "$OUT/summary.md"
echo
echo "RL done: $OUT"
