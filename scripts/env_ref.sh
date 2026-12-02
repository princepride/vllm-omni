#!/bin/bash
# Run a script with BOTH implementations importable: the reference's venv (upstream clone installed
# editable, vLLM-Omni's site-packages linked in) with the vLLM-Omni worktree first on PYTHONPATH.
SCRIPTS=$(dirname "$(readlink -f "$0")")
WORKTREE=${DA3_WORKTREE:-$HOME/vo-worktrees/da3}
REF_VENV=${DA3_REF_VENV:-$HOME/deploy/experiments/2026-12-01-da3-probe/venv}
cd "$WORKTREE" && CUDA_VISIBLE_DEVICES=${DA3_GPU:-0} HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub} HF_HUB_OFFLINE=1 PYTHONPATH="$WORKTREE" \
  exec "$REF_VENV/bin/python" "$SCRIPTS/$1" "${@:2}"
