#!/bin/bash
# Everything that is measured on the GPU, in the order it was run.
SCRIPTS=$(dirname "$(readlink -f "$0")"); EVIDENCE=$(dirname "$SCRIPTS"); cd "$SCRIPTS"
FILTER='Warn\|warn\|deprec\|FlashInfer\|NNPACK\|Quack\|INFO\|omegaconf\|register_resolver\|fallback\|__version\|development mode\|W1201\|W1202'

# 0. Parity: all six repositories at input_size 504, Large-1.1 at 1008 with and without TF32,
#    and the head-chunk diagnostic at 1008.
[ -n "${SKIP_PARITY_504:-}" ] || ./env_ref.sh parity.py small base large large11 giant giant11 > "$EVIDENCE/logs/parity_504.log" 2>&1
RES=1008 ./env_ref.sh parity.py large11 > "$EVIDENCE/logs/parity_1008.log" 2>&1
RES=1008 TF32=0 ./env_ref.sh parity.py large11 > "$EVIDENCE/logs/parity_1008_notf32.log" 2>&1
./env_omni.sh head_chunk_diag.py large11 1008 2>&1 | grep -v "$FILTER" > "$EVIDENCE/logs/head_chunk.log"

# 1. Head versus reference, one process per side.
for tag in small base large11 giant11; do
  for precision in fp16 bf16; do
    for side in reference port; do
      ./env_ref.sh perf.py $side $tag $precision 2>&1 | grep -v "$FILTER"
    done
  done
done > "$EVIDENCE/logs/perf.log" 2>&1

# 2. Capacity of the port.
{
  ./env_omni.sh capacity.py large11 fp16 280x504,504x504 31,62,124,128,248,496 views
  ./env_omni.sh capacity.py giant11 fp16 280x504,504x504 31,62,124,128,248 views
  ./env_omni.sh capacity.py giant11 fp16 280x504 496 views496
  ./env_omni.sh capacity.py small fp16 280x504,504x504 128 cap
  ./env_omni.sh capacity.py base fp16 280x504,504x504 128 cap
  ./env_omni.sh capacity.py large11 fp32 280x504,504x504 124,128 views
  ./env_omni.sh capacity.py giant11 fp32 280x504 124,128 views
  ./env_omni.sh capacity.py large11 fp16 574x1008,1008x1008 8,16,32 inputsize1008
} 2>&1 | grep -v "$FILTER" > "$EVIDENCE/logs/capacity.log"

# 3. The four served sizes over HTTP. Small resolves and downloads its Hub id itself.
{
  DA3_ONLINE_CACHE=${DA3_ONLINE_CACHE:-/tmp/da3-online-hf-cache} ./serve_and_measure.sh small depth-anything/DA3-SMALL 8341 online
  ./serve_and_measure.sh base depth-anything/DA3-BASE 8342
  ./serve_and_measure.sh large11 depth-anything/DA3-LARGE-1.1 8343
  ./serve_and_measure.sh giant11 depth-anything/DA3-GIANT-1.1 8344
} > "$EVIDENCE/logs/server.log" 2>&1

# 4. Offline Omni.generate.
./env_omni.sh offline_generate.py large11 robot 5 > "$EVIDENCE/logs/offline.log" 2>&1
echo done > "$EVIDENCE/logs/run_all.done"
