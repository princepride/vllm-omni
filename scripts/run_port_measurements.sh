#!/usr/bin/env bash
# Every measurement of the vLLM-Omni side, on the checked-out commit of WORKTREE. Run from the evidence directory:
#   WORKTREE=<vllm-omni checkout> PY=<python of an environment with vLLM-Omni's dependencies> \
#   REFERENCE_PY=<python of the reference environment, see scripts/reference_common.py> REFERENCE_DIR=<its directory> \
#   SAM3D_BODY_SNAPSHOT=<local snapshot of the checkpoint> CUDA_VISIBLE_DEVICES=<gpu> scripts/run_port_measurements.sh [port]
# The reference-side files (reference/*.npz, performance/reference.json) come from scripts/reference_run.py and
# scripts/perf_reference.py, which do not depend on the vLLM-Omni commit.
set -u
PORT=${1:-8432}
: "${WORKTREE:?}" "${PY:?}" "${REFERENCE_PY:?}" "${REFERENCE_DIR:?}" "${SAM3D_BODY_SNAPSHOT:?}" "${CUDA_VISIBLE_DEVICES:?}"
export PYTHONPATH=$WORKTREE HF_HUB_OFFLINE=1 REFERENCE_DIR SAM3D_BODY_SNAPSHOT
export VLLM_OMNI_COMMIT=$(git -C "$WORKTREE" rev-parse HEAD)
mkdir -p logs server
echo "$VLLM_OMNI_COMMIT" > logs/measured_commit.txt
git -C "$WORKTREE" status --short > logs/worktree_status_at_measurement.txt
step() { local name=$1; shift; "$@" > "logs/$name.log" 2>&1; echo "$name rc=$?"; }

step perf_port          "$PY" scripts/perf_port.py
step capacity           "$PY" scripts/capacity.py
step capacity_float32   "$PY" scripts/capacity.py float32
step batch_invariance   "$PY" scripts/batch_invariance.py
step mask_residual      "$PY" scripts/mask_residual.py
step attribution        "$REFERENCE_PY" scripts/attribution.py
step event_loop_stall   "$PY" scripts/event_loop_stall.py inputs/sam3_segmentation_response.json capacity/event_loop_stall.json
step offline_generate   "$PY" scripts/offline_generate.py

start=$(date +%s)
"$(dirname "$PY")/vllm" serve "$SAM3D_BODY_SNAPSHOT" --omni --host 127.0.0.1 --port "$PORT" \
  --served-model-name sam-3d-body-dinov3 > server/serve.log 2>&1 &
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $! 2> /dev/null || { echo "server exited"; exit 1; }
  sleep 2
done
echo "server ready after $(( $(date +%s) - start )) s" | tee server/startup.txt
step server_requests    scripts/server_requests.sh "$PORT"
step stretched_boxes    "$PY" -I scripts/stretched_boxes.py "$PORT"
step server_compare     "$PY" -I scripts/server_compare.py
step server_stats       "$PY" -I scripts/server_stats.py
step overlays           "$PY" -I scripts/overlays.py
echo "measurements done; the server on port $PORT is still running"
