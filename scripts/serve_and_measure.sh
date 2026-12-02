#!/bin/bash
# Serve one model with `vllm serve <repo> --omni`, send the evidence requests, stop the server, then
# compare the saved responses with the reference.
# usage: serve_and_measure.sh <tag> <repo> <port> [online]
#   online: start the server without HF_HUB_OFFLINE and with an empty Hub cache, so the Hub id is
#   resolved and the checkpoint downloaded by the server itself.
set -u
TAG=$1; REPO=$2; PORT=$3; MODE=${4:-offline}
SCRIPTS=$(dirname "$(readlink -f "$0")"); EVIDENCE=$(dirname "$SCRIPTS")
WORKTREE=${DA3_WORKTREE:-$HOME/vo-worktrees/da3}
OMNI_VENV=${DA3_OMNI_VENV:-$HOME/vllm-omni/.venv}
mkdir -p "$EVIDENCE/server/$TAG"
LOG="$EVIDENCE/server/$TAG/server.log"
if [ "$MODE" = online ]; then
  CACHE=${DA3_ONLINE_CACHE:?set DA3_ONLINE_CACHE to an empty directory}
  (cd "$WORKTREE" && CUDA_VISIBLE_DEVICES=${DA3_GPU:-0} HF_HUB_CACHE="$CACHE" PYTHONPATH="$WORKTREE" \
     "$OMNI_VENV/bin/vllm" serve "$REPO" --omni --host 127.0.0.1 --port "$PORT" ${DA3_SERVE_ARGS:-} > "$LOG" 2>&1 &)
  echo "vllm serve $REPO --omni --host 127.0.0.1 --port $PORT ${DA3_SERVE_ARGS:-}  (empty HF_HUB_CACHE, HF_HUB_OFFLINE unset)" > "$EVIDENCE/server/$TAG/command.txt"
else
  (cd "$WORKTREE" && CUDA_VISIBLE_DEVICES=${DA3_GPU:-0} HF_HUB_CACHE=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub} HF_HUB_OFFLINE=1 PYTHONPATH="$WORKTREE" \
     "$OMNI_VENV/bin/vllm" serve "$REPO" --omni --host 127.0.0.1 --port "$PORT" ${DA3_SERVE_ARGS:-} > "$LOG" 2>&1 &)
  echo "vllm serve $REPO --omni --host 127.0.0.1 --port $PORT ${DA3_SERVE_ARGS:-}  (HF_HUB_OFFLINE=1 with the checkpoint in the Hub cache)" > "$EVIDENCE/server/$TAG/command.txt"
fi
for _ in $(seq 1 400); do
  grep -q "Application startup complete" "$LOG" 2>/dev/null && break
  grep -q "Traceback" "$LOG" 2>/dev/null && { echo "server failed to start"; tail -5 "$LOG"; exit 1; }
  sleep 3
done
PID=$(ss -ltnp 2>/dev/null | grep "127.0.0.1:$PORT " | sed -n 's/.*pid=\([0-9]*\).*/\1/p' | head -1)
echo "server pid $PID"
"$SCRIPTS/env_omni.sh" server_requests.py "$TAG" "$PORT" 2>&1 | grep -v "Warn\|warn\|deprec\|FlashInfer\|NNPACK\|Quack"
kill "$PID"
for _ in $(seq 1 60); do ss -ltn | grep -q "127.0.0.1:$PORT " || break; sleep 1; done
ss -ltn | grep -q "127.0.0.1:$PORT " && { echo "server still listening"; exit 1; }
sed -i 's/\x1b\[[0-9;]*m//g' "$LOG"
"$SCRIPTS/env_ref.sh" server_compare.py "$TAG" 2>&1 | grep "default cameras\|raw depth\|Error\|Traceback"
