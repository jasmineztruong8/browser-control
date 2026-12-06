#!/usr/bin/env bash
# Upload the token-ablation results and runs to an existing Hugging Face dataset repo.
#
#   bash scripts/hf_upload_results.sh <user>/<dataset>              # runs from runs/gcp
#   bash scripts/hf_upload_results.sh <user>/<dataset> runs         # runs from another folder
#   DRY_RUN=1 bash scripts/hf_upload_results.sh <user>/<dataset>    # list what would be uploaded
#
# One commit on the Hub with:
#   results/token_ablation/summary.md and *.csv  -> the repo root
#   <runs dir>/<timestamp>-tok_*/ (finished)     -> runs/<run>/  (configs, summaries, metrics,
#                                                    demos and trajectories with every prompt)
#   <runs dir>/*.log                             -> runs/
# Files with the same path on the Hub are replaced; nothing there is deleted, and the dataset
# card (README.md) is left alone. The repo must already exist, so a typo can't create a new
# public one: create it on huggingface.co or with `hf repos create <id> --type dataset --private`.
# Log in once with `hf auth login`.
set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."

REPO=${1:-${HF_REPO:-}}
RUNS=${2:-runs/gcp}
RESULTS=${RESULTS_DIR:-results/token_ablation}
if [[ -z "$REPO" ]]; then
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

[[ -f "$RESULTS/summary.md" ]] || {
  echo "No $RESULTS/summary.md: run python scripts/token_ablation_report.py $RUNS first" >&2
  exit 1
}

# Stage only finished runs (an interrupted run has no summary.json), so the Hub matches the report.
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir "$stage/runs"
runs=0
for d in "$RUNS"/*-tok_*/; do
  if [[ ! -f "$d/summary.json" ]]; then
    echo "skipping unfinished run $(basename "$d")"
    continue
  fi
  cp -R "${d%/}" "$stage/runs/"
  runs=$((runs + 1))
done
((runs > 0)) || { echo "No finished tok_* runs in $RUNS" >&2; exit 1; }
for log in "$RUNS"/*.log; do cp "$log" "$stage/runs/"; done
cp "$RESULTS"/summary.md "$RESULTS"/*.csv "$stage/"

echo "$runs runs, $(du -sh "$stage" | cut -f1) staged for $REPO:"
(cd "$stage" && find . -maxdepth 2 -not -path . | sort | sed 's|^\./|  |')
if [[ -n "${DRY_RUN:-}" ]]; then
  echo "DRY_RUN is set: nothing uploaded."
  exit 0
fi

HF=${HF_CLI:-}
if [[ -z "$HF" ]]; then
  if [[ -x .venv/bin/hf ]]; then HF=.venv/bin/hf; else HF=$(command -v hf || true); fi
fi
[[ -n "$HF" ]] || { echo "hf CLI not found: pip install -U huggingface_hub" >&2; exit 1; }
"$HF" auth whoami >/dev/null 2>&1 || { echo "Not logged in to Hugging Face: run $HF auth login" >&2; exit 1; }
"$HF" datasets info "$REPO" >/dev/null 2>&1 || {
  echo "Dataset $REPO doesn't exist or this account can't see it; create it first (see the top of this script)" >&2
  exit 1
}
"$HF" upload "$REPO" "$stage" . --repo-type dataset \
  --commit-message "Token-ablation results: $runs runs ($(date +%Y-%m-%d))"
echo "Uploaded to https://huggingface.co/datasets/$REPO"
