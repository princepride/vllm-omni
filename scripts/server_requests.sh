#!/usr/bin/env bash
# End-to-end requests against a running server. Run from the evidence directory:  scripts/server_requests.sh [port]
# Server (final commit, GPU 1):
#   vllm serve <snapshot of jetjodh/sam-3d-body-dinov3> --omni --host 127.0.0.1 --port 8432 --served-model-name sam-3d-body-dinov3
# Writes server/<name>.json (first repetition of each request), server/timings.tsv (every repetition),
# server/gpu_memory.log (nvidia-smi before and after), server/errors.txt.
set -u
PORT=${1:-8432}
GPU=${CUDA_VISIBLE_DEVICES:-1}
URL=http://127.0.0.1:$PORT/v1/videos/bodies
REPS=5
mkdir -p server
gpu_mem() { echo "$1: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader -i "$GPU")" | tee -a server/gpu_memory.log; }
: > server/gpu_memory.log
printf 'request\trepetition\thttp\tseconds\tbytes\n' > server/timings.tsv
run() { # name, repetition, curl args...
  local name=$1 rep=$2; shift 2
  local out="server/$name.json"; [ "$rep" -gt 0 ] && out=/dev/null
  local t; t=$(curl -s -o "$out" -w '%{http_code}\t%{time_total}\t%{size_download}' "$URL" "$@")
  printf '%s\t%s\t%s\n' "$name" "$rep" "$t" | tee -a server/timings.tsv
}
V="video=@inputs/park-two-people-dog.mp4"
gpu_mem "after startup (weights loaded, warm-up done)"
# The first request after startup, then the same request again: what is left of the cold start after the warm-up.
run first_request_after_startup 0 -F "$V" -F "frames=<inputs/frames.json" -F "use_masks=false"
for rep in $(seq 0 $((REPS - 1))); do
  # frames.json (374 kB) fits the 1 MiB inline form-field limit ("<" sends the content as a plain field) ...
  run boxes_default               "$rep" -F "$V" -F "frames=<inputs/frames.json" -F "use_masks=false"
  run masks_default               "$rep" -F "$V" -F "frames=<inputs/frames.json"
  # ... and a file part ("@") has no such limit.
  run masks_intrinsics            "$rep" -F "$V" -F "frames=@inputs/frames.json;type=application/json" -F "intrinsics=<inputs/intrinsics_per_frame.json"
  run boxes_single_intrinsics     "$rep" -F "$V" -F "frames=@inputs/frames.json;type=application/json" -F "intrinsics=<inputs/intrinsics_single.json" -F "use_masks=false"
  run masks_intrinsics_vertices   "$rep" -F "$V" -F "frames=@inputs/frames.json;type=application/json" -F "intrinsics=<inputs/intrinsics_per_frame.json" -F "return_vertices=true"
  run still                       "$rep" -F "video=@inputs/park_frame_040.png" -F "frames=<inputs/frames_still.json"
done
# Two different requests at the same time, three times; each must equal its sequential answer.
for rep in 0 1 2; do
  ( run "concurrent_masks_default_$rep" 0 -F "$V" -F "frames=<inputs/frames.json" &
    run "concurrent_boxes_single_intrinsics_$rep" 0 -F "$V" -F "frames=@inputs/frames.json;type=application/json" -F "intrinsics=<inputs/intrinsics_single.json" -F "use_masks=false" &
    wait )
done
gpu_mem "after the requests above"
# Invalid requests.
: > server/errors.txt
err() { local name=$1; shift; printf '%s -> %s %s\n' "$name" "$(curl -s -o /tmp/sam3d_err.$$ -w '%{http_code}' "$URL" "$@")" "$(cat /tmp/sam3d_err.$$)" | tee -a server/errors.txt; rm -f /tmp/sam3d_err.$$; }
err no_frames            -F "$V"
err frame_out_of_range   -F "$V" -F 'frames=[{"frame_index": 124, "instances": [{"id": 0, "box": [10, 10, 100, 300]}]}]'
err mask_size_mismatch   -F "video=@inputs/park_frame_040.png" -F 'frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [10, 10, 100, 300], "mask": {"size": [2, 2], "counts": [4]}}]}]'
err not_a_video          -F "video=@inputs/frames.json" -F "frames=<inputs/frames_still.json"
err id_beyond_int32      -F "$V" -F 'frames=[{"frame_index": 0, "instances": [{"id": 4294967296, "box": [10, 10, 100, 300]}]}]'
err huge_box             -F "$V" -F 'frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [0, 0, 1e30, 1e30]}]}]'
err infinite_focal       -F "$V" -F 'frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [10, 10, 100, 300]}]}]' -F 'intrinsics=[[1e300, 0, 240], [0, 1e300, 416], [0, 0, 1]]'
err colliding_intrinsics -F "$V" -F 'frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [10, 10, 100, 300]}]}]' -F 'intrinsics={"0": [[600, 0, 240], [0, 600, 416], [0, 0, 1]], "00": [[700, 0, 240], [0, 700, 416], [0, 0, 1]]}'
# Degenerate but valid: an inclusive one-pixel box and a box that collapses in float32 must give finite bodies.
run degenerate_boxes 0 -F "$V" -F 'frames=[{"frame_index": 0, "instances": [{"id": 0, "box": [200, 400, 200, 400]}, {"id": 1, "box": [10, 10, 10.00000001, 10.00000001]}]}]'
