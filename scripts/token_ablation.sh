#!/usr/bin/env bash
# Token-optimization ablation: for each prompt variant and seed, train an SFT adapter on the v1
# demos (the sft_v1 setup of results/v2_sft_vs_rl) and evaluate it greedily on the 47 v2 test
# tasks with the same prompt variant. Run on the GPU VM from the repo, ideally inside tmux:
#
#   bash scripts/token_ablation.sh                                   # every variant, seeds 0 1
#   VARIANTS="baseline combined" SEEDS=0 bash scripts/token_ablation.sh
#   EXTRA="training.epochs=2" bash scripts/token_ablation.sh      # extra overrides for every run
#
# Finished runs are skipped, so running it again resumes. Each (variant, seed) takes about
# 15 minutes on an L4. Summarize with: python scripts/token_ablation_report.py <runs dir>
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-.venv/bin/python}
SEEDS=${SEEDS:-"0 1"}
VARIANTS=${VARIANTS:-"baseline relative_url dedupe_text text_300 no_text minimal_system history_1 combined"}
RUNS=${RUNS_DIR:-runs}
CKPT=${CHECKPOINT_DIR:-checkpoints}
EXTRA=${EXTRA:-}

overrides() {
  case "$1" in
    baseline) ;;
    relative_url) echo "observation.relative_url=true" ;;
    dedupe_text) echo "observation.dedupe_page_text=true" ;;
    text_300) echo "observation.max_page_text_chars=300" ;;
    no_text) echo "observation.include_page_text=false" ;;
    minimal_system) echo "prompt.template_dir=experiments/prompts/minimal" ;;
    history_1) echo "agent.history_length=1" ;;
    combined) echo "observation.relative_url=true observation.dedupe_page_text=true" \
      "prompt.template_dir=experiments/prompts/minimal" ;;
    *) echo "unknown variant: $1" >&2; return 1 ;;
  esac
}

for variant in $VARIANTS; do
  args=$(overrides "$variant")
  # shellcheck disable=SC2086  # $args and $EXTRA are lists of KEY=VALUE overrides
  for seed in $SEEDS; do
    name="tok_${variant}_s${seed}"
    if compgen -G "$RUNS/*-${name}_test/summary.json" >/dev/null; then
      echo "== $name: done, skipping"
      continue
    fi
    echo "== $name: ${args:-(defaults)}"
    [[ -d "$CKPT/$name" ]] || $PY -m browser_agent.training.sft \
      --config experiments/configs/sft.yaml --set run.name="$name" run.seed="$seed" $args $EXTRA
    $PY -m browser_agent.rollout --config experiments/configs/sft.yaml \
      --set run.name="${name}_test" run.seed="$seed" policy.adapter_path="$CKPT/$name" \
      tasks.path=data/tasks/mock_shop_v2.json tasks.split=test $args $EXTRA
  done
done
echo "All done. Fetch the runs and summarize with scripts/token_ablation_report.py"
