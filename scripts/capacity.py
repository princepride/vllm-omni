"""Peak GPU memory and latency of one joint forward of the port against the number of views.

Synthetic normally distributed inputs of the given network sizes; FP16 autocast unless stated.
One warm-up forward, then REPETITIONS timed forwards with torch.cuda.synchronize (2 when a
forward takes longer than 15 s). Peak memory is torch.cuda.max_memory_allocated/reserved over
the timed forwards and includes the weights.

Usage: env_omni.sh capacity.py <tag> <fp16|bf16|fp32> <HxW,HxW,...> <views,views,...> <label>
Writes capacity/capacity_<tag>_<precision>_<label>.json.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time

import torch

import common

tag, precision = sys.argv[1], sys.argv[2]
shapes = [tuple(int(v) for v in s.split("x")) for s in sys.argv[3].split(",")]
view_counts = [int(v) for v in sys.argv[4].split(",")]
label = sys.argv[5]
REPETITIONS = 5
dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
pipe, _ = common.load_port(common.REPOS[tag], dtype)
pipe = pipe.to("cuda").eval()
weights_gib = torch.cuda.memory_allocated() / 2**30
generator = torch.Generator().manual_seed(0)
rows = []
for height, width in shapes:
    for views in view_counts:
        x = torch.randn(views, 3, height, width, generator=generator)
        row = {"repo": common.REPOS[tag], "precision": precision, "network_hw": [height, width], "patches_per_view": height * width // 196,
               "views": views, "tokens": views * (height * width // 196 + 1)}
        try:
            with torch.inference_mode():
                torch.cuda.synchronize()
                start = time.perf_counter()
                out = pipe._infer(x)
                torch.cuda.synchronize()
                warmup_seconds = time.perf_counter() - start
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                seconds = []
                for _ in range(2 if warmup_seconds > 15 else REPETITIONS):
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    out = pipe._infer(x)
                    torch.cuda.synchronize()
                    seconds.append(time.perf_counter() - start)
            row.update(warmup_seconds=warmup_seconds, seconds=seconds, seconds_median=statistics.median(seconds), seconds_min=min(seconds),
                       seconds_max=max(seconds), peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                       peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                       all_finite=bool(all(torch.isfinite(v).all() for v in out.values())))
            del out
        except torch.OutOfMemoryError:
            row["error"] = "out of memory"
        rows.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "seconds"}), flush=True)
        torch.cuda.empty_cache()
        if "error" in row:
            break
path = os.path.join(common.EVIDENCE, "capacity", f"capacity_{tag}_{precision}_{label}.json")
json.dump({"environment": common.environment(), "weights_allocated_gib": weights_gib, "rows": rows}, open(path, "w"), indent=1)
