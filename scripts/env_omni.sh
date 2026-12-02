#!/bin/bash
# Run a script in the vLLM-Omni environment with the worktree's code.
SCRIPTS=$(dirname "$(readlink -f "$0")")
WORKTREE=${DA3_WORKTREE:-$HOME/vo-worktrees/da3}
OMNI_VENV=${DA3_OMNI_VENV:-$HOME/vllm-omni/.venv}
cd "$WORKTREE" && CUDA_VISIBLE_DEVICES=${DA3_GPU:-0} HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub} HF_HUB_OFFLINE=${HF_HUB_OFFLINE-1} PYTHONPATH="$WORKTREE" \
  exec "$OMNI_VENV/bin/python" "$SCRIPTS/$1" "${@:2}"
