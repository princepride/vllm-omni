"""Head-versus-reference performance of one network forward on identical input tensors.

One side per process, so peak memory is that side's alone. Both sides run in the same Python
environment with vllm_omni imported first (vLLM disables PyTorch's cuDNN attention backend at
import, so both use the same attention kernel), the same autocast precision, the same views
(the frames a default server request samples, at input_size 504), in inference mode, with
torch.cuda.synchronize around every timed forward.

Usage: env_ref.sh perf.py <reference|port> <tag> <fp16|bf16>
Writes perf/perf_<tag>_<precision>_<side>.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import statistics
import sys
import time

import torch

import common

side, tag, precision = sys.argv[1], sys.argv[2], sys.argv[3]
WARMUP, REPETITIONS, RES = 2, 7, 504
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[precision]
repo = common.REPOS[tag]

import vllm_omni  # noqa: E402,F401
from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P  # noqa: E402

torch.backends.cudnn.benchmark = False
if side == "reference":
    DepthAnything3 = common.import_reference()
    model = DepthAnything3.from_pretrained(repo).to("cuda").eval().model
else:
    pipe, _ = common.load_port(repo, dtype)
    model = pipe.to("cuda").eval().model
torch.cuda.synchronize()
weights_gib = torch.cuda.memory_allocated() / 2**30

records = []
for clip in common.CLIPS:
    stride = common.STRIDES["default"][clip]
    frames = common.decode(clip)[::stride]
    sizes = P.network_sizes(*frames[0].shape[:2], RES)
    x = torch.stack([P.preprocess(frame, sizes) for frame in frames]).to("cuda")[None]
    torch.cuda.synchronize()

    def forward():
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            return model(x)

    for _ in range(WARMUP):
        out = forward()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    seconds = []
    for _ in range(REPETITIONS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = forward()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    depth = out["depth"][0].float().cpu().numpy()
    record = {
        "side": side, "repo": repo, "snapshot": os.path.basename(common.snapshot(repo)), "precision": precision, "clip": clip,
        "frame_stride": stride, "views": len(frames), "network_hw": list(sizes[1]), "input_size": RES,
        "warmup": WARMUP, "repetitions": REPETITIONS, "seconds": seconds,
        "seconds_median": statistics.median(seconds), "seconds_min": min(seconds), "seconds_max": max(seconds),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "weights_allocated_gib": weights_gib,
        "depth_sha256": hashlib.sha256(depth.tobytes()).hexdigest(),
        "extrinsics_sha256": hashlib.sha256(out["extrinsics"][0].float().cpu().numpy().tobytes()).hexdigest(),
    }
    records.append(record)
    print(json.dumps({k: v for k, v in record.items() if k != "seconds"}), flush=True)
    del out, x
    torch.cuda.empty_cache()
path = os.path.join(common.EVIDENCE, "perf", f"perf_{tag}_{precision}_{side}.json")
json.dump({"environment": common.environment(), "records": records}, open(path, "w"), indent=1)
