#!/usr/bin/env bash
# The one-day WebArena pilot, run ON the GPU VM (scripts/gcp/vm.sh webarena starts it in tmux).
#
#  1. start WebArena's shopping site in Docker and record what it costs (disk, RAM, start time)
#  2. build a cart-task set on the real catalog (scripts/webarena/make_pilot_tasks.py)
#  3. replay the scripted demos: checks the environment, resets and success checks
#  4. run the base model and both committed adapters greedily, zero-shot, with a video per
#     episode, with the full observation and with the trimmed one
#  5. write summary.md (scripts/webarena/pilot_report.py)
#
# Everything lands in runs/webarena_pilot/<timestamp>/; `vm.sh fetch` copies it back.
# Settings: N_ADD/N_UPDATE/N_REMOVE (task counts), RUNS (which policy runs), SHOWCASE_TASKS.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
if docker info >/dev/null 2>&1; then export DOCKER=docker; else export DOCKER="sudo docker"; fi
export WEBARENA_SHOP_CONTAINER=webarena-shopping
OUT="runs/webarena_pilot/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
TASKS="$OUT/webarena_pilot.json"
log() { echo; echo "== $(date +%H:%M:%S) $*"; }

if ! command -v docker >/dev/null; then
  log "Installing Docker"
  sudo apt-get update -qq && sudo apt-get install -y -qq docker.io >/dev/null
  export DOCKER="sudo docker"
fi

log "Starting the shopping site"
t0=$(date +%s)
bash scripts/webarena/start_shop.sh | tee "$OUT/start_shop.log"
shop_up_s=$(( $(date +%s) - t0 ))

{
  echo "## Machine and site"
  echo
  echo "| | |"
  echo "| --- | --- |"
  echo "| Machine | $(curl -s -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/machine-type | awk -F/ '{print $NF}') ($(nproc) vCPU, $(free -g | awk '/Mem:/{print $2}') GB RAM) |"
  echo "| GPU | $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo none) |"
  echo "| Site image | $($DOCKER image inspect am1n3e/webarena-verified-shopping --format '{{.Size}}' | awk '{printf "%.1f GB unpacked", $1/1e9}') |"
  echo "| Site start (pull + boot) | ${shop_up_s} s |"
  echo "| Site memory | $($DOCKER stats --no-stream --format '{{.MemUsage}}' $WEBARENA_SHOP_CONTAINER) |"
  echo "| Disk after setup | $(df -h / | awk 'NR==2{print $3" used of "$2}') |"
  echo "| Home page load | $(curl -s -o /dev/null -w '%{time_total}' http://localhost:7770/) s |"
} > "$OUT/machine.md"
cat "$OUT/machine.md"

log "Building tasks"
$PY scripts/webarena/make_pilot_tasks.py --container "$WEBARENA_SHOP_CONTAINER" --out "$TASKS" \
  --add "${N_ADD:-16}" --update "${N_UPDATE:-7}" --remove "${N_REMOVE:-7}" 2>&1 | tail -3

run() { # name config extra-overrides...
  local name=$1 config=$2; shift 2
  log "Run: $name"
  $PY -m browser_agent.rollout --config "$config" --set tasks.path="$TASKS" \
    run.output_dir="$OUT" run.name="$name" env.record_video_dir="$OUT/videos_$name" \
    env.block_external_requests=true "$@" 2>&1 | grep -v "pipe closed" | tee -a "$OUT/runs.log" | tail -4
}
FULL=experiments/configs/webarena_pilot.yaml
TRIM=experiments/configs/webarena_pilot_trimmed.yaml
HF=(policy.name=hf policy.temperature=0)

run scripted "$FULL"
for r in ${RUNS:-base_full sft_full rl_full sft_trimmed rl_trimmed}; do
  case $r in
    base_full) run "$r" "$FULL" "${HF[@]}" ;;
    sft_full) run "$r" "$FULL" "${HF[@]}" policy.adapter_path=checkpoints/sft ;;
    rl_full) run "$r" "$FULL" "${HF[@]}" policy.adapter_path=checkpoints/grpo_subgoal ;;
    sft_trimmed) run "$r" "$TRIM" "${HF[@]}" policy.adapter_path=checkpoints/sft ;;
    rl_trimmed) run "$r" "$TRIM" "${HF[@]}" policy.adapter_path=checkpoints/grpo_subgoal ;;
  esac
done

# Clips with product images (external requests allowed), for watching rather than timing.
log "Showcase clips with images"
$PY -m browser_agent.rollout --config "$TRIM" --set tasks.path="$TASKS" "${HF[@]}" \
  policy.adapter_path=checkpoints/grpo_subgoal tasks.limit="${SHOWCASE_TASKS:-4}" \
  run.output_dir="$OUT/showcase" run.name=showcase env.record_video_dir="$OUT/showcase_videos" \
  2>&1 | grep -v "pipe closed" | tail -3 || true

log "Report"
$PY scripts/webarena/pilot_report.py "$OUT"
cat "$OUT/summary.md" | head -40
echo
echo "Pilot done: $OUT"
