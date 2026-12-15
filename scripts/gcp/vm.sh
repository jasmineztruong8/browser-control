#!/usr/bin/env bash
# Manage the team's GPU VM on Google Cloud. Run from your own machine; see docs/gcp.md.
#
#   scripts/gcp/vm.sh create            create the VM (settings in scripts/gcp/config.env)
#   scripts/gcp/vm.sh setup             clone the repo on the VM and install everything
#   scripts/gcp/vm.sh pilot [KEY=VALUE] run the compute pilot in the background on the VM
#   scripts/gcp/vm.sh logs              follow the pilot's output (Ctrl-C stops following only)
#   scripts/gcp/vm.sh webarena [K=V]    run the WebArena shopping pilot in the background on the VM
#   scripts/gcp/vm.sh webarena-logs     follow the WebArena pilot's output
#   scripts/gcp/vm.sh webarena-train    train on WebArena's shop and test on the pilot's 30 tasks
#   scripts/gcp/vm.sh webarena-rl       RLOO, GRPO, GRPO-subgoal on WebArena (after webarena-train)
#   scripts/gcp/vm.sh shop              start WebArena's shopping site on the VM (after a VM start)
#   scripts/gcp/vm.sh tunnel            show the VM's shop at http://localhost:7770 here (Ctrl-C ends)
#   scripts/gcp/vm.sh fetch             copy the VM's runs/ to runs/gcp/ here
#   scripts/gcp/vm.sh ssh               open a shell on the VM
#   scripts/gcp/vm.sh status | start | stop | delete
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
REMOTE_DIR="browser-control" # relative to the VM user's home directory

# Settings from the command-line environment win (ZONE=... vm.sh create), then
# config.local.env, then config.env. config.local.env uses plain assignments, so remember
# what the environment set and put it back afterwards; config.env only fills in what's unset.
SETTINGS=(PROJECT ZONE VM_NAME MACHINE_TYPE GPU_TYPE GPU_COUNT IMAGE_FAMILY DISK_GB SPOT
  EXTERNAL_IP MAX_RUN_HOURS REPO_URL BRANCH)
env_settings="$(for v in "${SETTINGS[@]}"; do if [[ -n "${!v+x}" ]]; then declare -p "$v"; fi; done)"
# shellcheck source=/dev/null
[[ -f "$HERE/config.local.env" ]] && source "$HERE/config.local.env"
eval "$env_settings"
# shellcheck source-path=SCRIPTDIR
source "$HERE/config.env"

die() {
  echo "error: $*" >&2
  exit 1
}

[[ -n "$PROJECT" ]] || die "set PROJECT in scripts/gcp/config.local.env (see docs/gcp.md)"
command -v gcloud >/dev/null || die "gcloud not found: install the Google Cloud CLI first"

# gcloud crashes on Python 3.9 (macOS's default python3). Point it at a newer one if we can.
if [[ -z "${CLOUDSDK_PYTHON:-}" ]]; then
  for py in python3.13 python3.12 python3.11 python3.10 python3 /opt/homebrew/bin/python3 \
    /Applications/anaconda3/bin/python3 "$HOME"/{anaconda3,miniconda3,opt/anaconda3}/bin/python3; do
    if command -v "$py" >/dev/null &&
      "$py" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
      CLOUDSDK_PYTHON="$(command -v "$py")"
      export CLOUDSDK_PYTHON
      break
    fi
  done
fi

GC=(gcloud --project "$PROJECT")
ZONE_ARGS=(--zone "$ZONE")
REGION="${ZONE%-*}" # us-central1-a -> us-central1

# Without a public IP, ssh and scp go through Google's IAP tunnel instead.
SSH_ARGS=("${ZONE_ARGS[@]}")
[[ "$EXTERNAL_IP" == "true" ]] || SSH_ARGS+=(--tunnel-through-iap)

remote() { "${GC[@]}" compute ssh "$VM_NAME" "${SSH_ARGS[@]}" --command "$1"; }

# A VM without a public IP still needs outbound internet (git, pip, the model download, apt).
# Cloud NAT provides that without letting anything in. IAP needs SSH open to Google's IAP range.
# Safe to rerun: each piece is only created if it's missing.
ensure_private_networking() {
  local router="browser-agent-router" nat="browser-agent-nat" rule="allow-ssh-from-iap"
  "${GC[@]}" services enable iap.googleapis.com
  if ! "${GC[@]}" compute firewall-rules describe "$rule" >/dev/null 2>&1; then
    echo "Allowing SSH from Google's IAP range (35.235.240.0/20)"
    "${GC[@]}" compute firewall-rules create "$rule" --network default \
      --direction INGRESS --allow tcp:22 --source-ranges 35.235.240.0/20
  fi
  if ! "${GC[@]}" compute routers describe "$router" --region "$REGION" >/dev/null 2>&1; then
    echo "Creating Cloud Router $router in $REGION"
    "${GC[@]}" compute routers create "$router" --network default --region "$REGION"
  fi
  if ! "${GC[@]}" compute routers nats describe "$nat" --router "$router" --region "$REGION" \
    >/dev/null 2>&1; then
    echo "Creating Cloud NAT $nat (outbound internet for the VM)"
    "${GC[@]}" compute routers nats create "$nat" --router "$router" --region "$REGION" \
      --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges
  fi
}

current_branch() {
  if [[ -n "$BRANCH" ]]; then
    echo "$BRANCH"
    return
  fi
  local b
  b="$(git -C "$REPO_ROOT" branch --show-current)"
  if ! git -C "$REPO_ROOT" ls-remote --exit-code --heads origin "$b" >/dev/null 2>&1; then
    die "branch '$b' isn't on GitHub yet; push it or set BRANCH=main"
  fi
  if [[ -n "$(git -C "$REPO_ROOT" log "origin/$b..$b" --oneline 2>/dev/null)" ]]; then
    echo "warning: '$b' has local commits that aren't pushed; the VM won't see them" >&2
  fi
  echo "$b"
}

# Clone or update the repo on the VM at the chosen branch.
sync_code() {
  local branch
  branch="$(current_branch)"
  echo "VM will use branch: $branch"
  remote "set -e
    [ -d $REMOTE_DIR/.git ] || git clone -q $REPO_URL $REMOTE_DIR
    cd $REMOTE_DIR
    git fetch -q origin
    git checkout -q $branch
    git pull -q --ff-only origin $branch
    git log -1 --format='VM code: %h %s'"
}

newest_image_family() {
  # Filtered here rather than with --filter, which rejects regex combinations like these.
  gcloud compute images list --project deeplearning-platform-release --no-standard-images \
    --format="value(family)" | grep -E '^common-cu.*ubuntu' | grep -v -E 'arm|aarch' |
    sort -uV | tail -1
}

cmd_create() {
  local family="$IMAGE_FAMILY"
  if [[ -z "$family" ]]; then
    family="$(newest_image_family)"
    [[ -n "$family" ]] || die "couldn't find a Deep Learning VM image; set IMAGE_FAMILY"
  fi
  local args=(
    --machine-type "$MACHINE_TYPE"
    --image-project deeplearning-platform-release
    --image-family "$family"
    --boot-disk-size "${DISK_GB}GB"
    --boot-disk-type pd-balanced
    --maintenance-policy TERMINATE # required for VMs with GPUs
    --metadata install-nvidia-driver=True
    --scopes cloud-platform
  )
  if [[ "$EXTERNAL_IP" != "true" ]]; then
    ensure_private_networking
    args+=(--no-address)
  fi
  [[ -n "$GPU_TYPE" ]] && args+=(--accelerator "type=$GPU_TYPE,count=$GPU_COUNT")
  [[ "$SPOT" == "true" ]] && args+=(--provisioning-model SPOT)
  [[ "$MAX_RUN_HOURS" != "0" ]] && args+=(--max-run-duration "${MAX_RUN_HOURS}h")
  if [[ "$SPOT" == "true" || "$MAX_RUN_HOURS" != "0" ]]; then
    args+=(--instance-termination-action STOP)
  fi

  echo "Creating $VM_NAME ($MACHINE_TYPE${GPU_TYPE:+ + $GPU_TYPE}, image $family) in $PROJECT/$ZONE"
  "${GC[@]}" compute instances create "$VM_NAME" "${ZONE_ARGS[@]}" "${args[@]}"
  echo
  echo "Created. Next: scripts/gcp/vm.sh setup"
  [[ "$MAX_RUN_HOURS" != "0" ]] && echo "The VM stops itself ${MAX_RUN_HOURS}h after each start."
  return 0
}

cmd_setup() {
  sync_code
  remote "bash $REMOTE_DIR/scripts/gcp/remote_setup.sh"
}

cmd_pilot() {
  sync_code
  # Pass overrides through the environment; the notebook appends PILOT_OVERRIDES to OVERRIDES.
  local overrides="${*:-}"
  remote "set -e
    cd $REMOTE_DIR
    if tmux has-session -t pilot 2>/dev/null; then
      echo 'A pilot is already running. Follow it with: scripts/gcp/vm.sh logs'; exit 1
    fi
    mkdir -p runs
    tmux new-session -d -s pilot \"PILOT_OVERRIDES='$overrides' bash scripts/gcp/remote_pilot.sh 2>&1 | tee runs/pilot.log\"
    echo 'Pilot started on the VM. It keeps running if you disconnect.'"
  echo "Follow it with: scripts/gcp/vm.sh logs     When it's done: scripts/gcp/vm.sh fetch"
}

cmd_logs() { remote "tail -n 200 -f $REMOTE_DIR/runs/pilot.log"; }

# Settings for scripts/webarena/run_pilot.sh (N_ADD=, RUNS=, ...) go after the command.
cmd_webarena() {
  sync_code
  local settings="${*:-}"
  remote "set -e
    cd $REMOTE_DIR
    if tmux has-session -t webarena 2>/dev/null; then
      echo 'The WebArena pilot is already running. Follow it with: scripts/gcp/vm.sh webarena-logs'
      exit 1
    fi
    mkdir -p runs
    tmux new-session -d -s webarena \"env $settings bash scripts/webarena/run_pilot.sh 2>&1 | tee runs/webarena_pilot.log\"
    echo 'WebArena pilot started on the VM. It keeps running if you disconnect.'"
  echo "Follow it with: scripts/gcp/vm.sh webarena-logs     When it's done: scripts/gcp/vm.sh fetch"
}

# Settings for scripts/webarena/run_training.sh (EPOCHS=, N_TRAIN_ADD=, ...) go after the command.
cmd_webarena_train() {
  sync_code
  local settings="${*:-}"
  remote "set -e
    cd $REMOTE_DIR
    if tmux has-session -t webarena-train 2>/dev/null; then
      echo 'WebArena training is already running. Follow it with: scripts/gcp/vm.sh webarena-train-logs'
      exit 1
    fi
    mkdir -p runs
    tmux new-session -d -s webarena-train \"env $settings bash scripts/webarena/run_training.sh 2>&1 | tee runs/webarena_train.log\"
    echo 'WebArena training started on the VM. It keeps running if you disconnect.'"
  echo "Follow it with: scripts/gcp/vm.sh webarena-train-logs     When it's done: scripts/gcp/vm.sh fetch"
}

cmd_webarena_train_logs() { remote "tail -n 200 -f $REMOTE_DIR/runs/webarena_train.log"; }

# Settings for scripts/webarena/run_rl.sh (RL_BUDGET=, CONDITIONS=) go after the command.
cmd_webarena_rl() {
  sync_code
  local settings="${*:-}"
  remote "set -e
    cd $REMOTE_DIR
    if tmux has-session -t webarena-rl 2>/dev/null; then
      echo 'WebArena RL is already running. Follow it with: scripts/gcp/vm.sh webarena-rl-logs'
      exit 1
    fi
    mkdir -p runs
    tmux new-session -d -s webarena-rl \"env $settings bash scripts/webarena/run_rl.sh 2>&1 | tee -a runs/webarena_rl.log\"
    echo 'WebArena RL queued on the VM (it starts when webarena-train ends).'"
  echo "Follow it with: scripts/gcp/vm.sh webarena-rl-logs     When it's done: scripts/gcp/vm.sh fetch"
}

cmd_webarena_rl_logs() { remote "tail -n 200 -f $REMOTE_DIR/runs/webarena_rl.log"; }

cmd_webarena_logs() { remote "tail -n 200 -f $REMOTE_DIR/runs/webarena_pilot.log"; }

# WebArena's shop in Docker on the VM. Containers don't come back after a VM stop, so run this
# after every start; the image stays on the disk, so it only takes about a minute.
cmd_shop() {
  remote "cd $REMOTE_DIR
    if docker info >/dev/null 2>&1; then D=docker; else D='sudo docker'; fi
    DOCKER=\"\$D\" bash scripts/webarena/start_shop.sh"
}

# Forward the VM's port 7770 to this machine over SSH (through IAP), so a browser here, and
# demo/run.py --webarena, reach the shop at http://localhost:7770. It must be 7770 locally too:
# Magento redirects every page to the base URL it was set up with, http://localhost:7770.
cmd_tunnel() {
  if lsof -iTCP:7770 -sTCP:LISTEN >/dev/null 2>&1; then
    die "port 7770 is already in use here (an earlier tunnel?): lsof -iTCP:7770 -sTCP:LISTEN"
  fi
  echo "Shop at http://localhost:7770 while this runs. Ctrl-C closes the tunnel."
  "${GC[@]}" compute ssh "$VM_NAME" "${SSH_ARGS[@]}" -- -N -L 7770:localhost:7770 \
    -o ControlMaster=no -o ControlPath=none -o ExitOnForwardFailure=yes -o ServerAliveInterval=30
}

cmd_fetch() {
  local dest="$REPO_ROOT/runs/gcp"
  mkdir -p "$dest"
  "${GC[@]}" compute scp --recurse "${SSH_ARGS[@]}" "$VM_NAME:$REMOTE_DIR/runs/*" "$dest/"
  echo "Copied to $dest"
}

case "${1:-}" in
  create) cmd_create ;;
  setup) cmd_setup ;;
  pilot) shift && cmd_pilot "$@" ;;
  logs) cmd_logs ;;
  webarena) shift && cmd_webarena "$@" ;;
  webarena-logs) cmd_webarena_logs ;;
  webarena-train) shift && cmd_webarena_train "$@" ;;
  webarena-train-logs) cmd_webarena_train_logs ;;
  webarena-rl) shift && cmd_webarena_rl "$@" ;;
  webarena-rl-logs) cmd_webarena_rl_logs ;;
  fetch) cmd_fetch ;;
  shop) cmd_shop ;;
  tunnel) cmd_tunnel ;;
  ssh) "${GC[@]}" compute ssh "$VM_NAME" "${SSH_ARGS[@]}" ;;
  status)
    "${GC[@]}" compute instances describe "$VM_NAME" "${ZONE_ARGS[@]}" \
      --format="table(name,status,machineType.basename(),scheduling.provisioningModel)"
    ;;
  start) "${GC[@]}" compute instances start "$VM_NAME" "${ZONE_ARGS[@]}" ;;
  stop) "${GC[@]}" compute instances stop "$VM_NAME" "${ZONE_ARGS[@]}" ;;
  delete) "${GC[@]}" compute instances delete "$VM_NAME" "${ZONE_ARGS[@]}" ;;
  *)
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac
