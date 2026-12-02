#!/usr/bin/env bash
# Start one more server variant, send the boxes-only and the boxes-and-masks request, keep the responses and stop it.
# Run from the evidence directory:  PY=<python> CUDA_VISIBLE_DEVICES=<gpu> scripts/server_variant.sh <name> <port> <model> [vllm serve options]
#   float32:  scripts/server_variant.sh float32 8433 "$SAM3D_BODY_SNAPSHOT" --dtype float32
#   hub id:   HF_HUB_CACHE=<empty directory> scripts/server_variant.sh hub_id 8434 jetjodh/sam-3d-body-dinov3   (without HF_HUB_OFFLINE)
# Writes server_<name>/serve.log, startup.txt, timings.tsv, gpu_memory.log and the first response of each request.
# The server is stopped through the PID that `ss -ltnp` reports for the port.
set -u
NAME=$1 PORT=$2 MODEL=$3; shift 3
: "${PY:?}" "${CUDA_VISIBLE_DEVICES:?}"
OUT=server_$NAME
URL=http://127.0.0.1:$PORT/v1/videos/bodies
mkdir -p "$OUT"
echo "vllm serve $MODEL --omni --host 127.0.0.1 --port $PORT --served-model-name sam-3d-body-dinov3 $*" > "$OUT/command.txt"
start=$(date +%s)
"$(dirname "$PY")/vllm" serve "$MODEL" --omni --host 127.0.0.1 --port "$PORT" --served-model-name sam-3d-body-dinov3 "$@" > "$OUT/serve.log" 2>&1 &
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  if ! kill -0 $! 2> /dev/null; then
    wait $!
    echo "server exited with status $? after $(( $(date +%s) - start )) s without becoming ready" | tee "$OUT/startup.txt"
    exit 1
  fi
  sleep 2
done
echo "server ready after $(( $(date +%s) - start )) s" | tee "$OUT/startup.txt"
echo "after startup: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")" | tee "$OUT/gpu_memory.log"
printf 'request\trepetition\thttp\tseconds\tbytes\n' > "$OUT/timings.tsv"
run() { # name, repetition, curl args...
  local name=$1 rep=$2; shift 2
  local out="$OUT/$name.json"; [ "$rep" -gt 0 ] && out=/dev/null
  printf '%s\t%s\t%s\n' "$name" "$rep" "$(curl -s -o "$out" -w '%{http_code}\t%{time_total}\t%{size_download}' "$URL" "$@")" | tee -a "$OUT/timings.tsv"
}
for rep in 0 1 2; do
  run boxes_default "$rep" -F "video=@inputs/park-two-people-dog.mp4" -F "frames=<inputs/frames.json" -F "use_masks=false"
  run masks_default "$rep" -F "video=@inputs/park-two-people-dog.mp4" -F "frames=<inputs/frames.json"
done
echo "after the requests: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$CUDA_VISIBLE_DEVICES")" | tee -a "$OUT/gpu_memory.log"
PID=$(ss -ltnp | grep "127.0.0.1:$PORT " | grep -o 'pid=[0-9]*' | cut -d= -f2)
kill "$PID"
while kill -0 "$PID" 2> /dev/null; do sleep 1; done
echo "server stopped"
