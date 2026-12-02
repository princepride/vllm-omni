"""Peak memory of one forward above input_size 504: the port's depth-head chunking against chunks of eight views.

The reference decodes eight views at a time at any resolution; the port lowers the chunk as the views
grow (HEAD_CHUNK_PIXELS). Synthetic inputs at the view cap of each size, FP16 autocast, one warm-up
and one measured forward per setting.
Usage: env_omni.sh head_chunk_memory.py <tag>   (writes capacity/head_chunk_memory_<tag>.json)
"""

import json
import os
import sys
import time

import torch

import common
from vllm_omni.diffusion.models.depth_anything_3 import da3_model as M
from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P

tag = sys.argv[1]
pipe, _ = common.load_port(common.REPOS[tag], torch.float16)
pipe = pipe.to("cuda").eval()
default_pixels = M.HEAD_CHUNK_PIXELS
records = []
for height, width in ((1008, 1008), (574, 1008), (1022, 1022)):
    views = P.max_views(max(height, width))
    inputs = torch.randn(1, views, 3, height, width, device="cuda")
    for label, pixels in (("port", default_pixels), ("chunks of 8 views, as the reference", 8 * height * width)):
        M.HEAD_CHUNK_PIXELS = pixels
        for _ in range(2):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                pipe.model(inputs)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
        records.append({"network_hw": [height, width], "views": views, "head_chunking": label,
                        "views_per_chunk": min(M.HEAD_CHUNK_SIZE, max(1, pixels // (height * width))), "seconds": seconds,
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30, "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30})
        print(json.dumps(records[-1]), flush=True)
    M.HEAD_CHUNK_PIXELS = default_pixels
    del inputs
json.dump({"repo": common.REPOS[tag], "precision": "FP16 autocast", "environment": common.environment(), "records": records},
          open(os.path.join(common.EVIDENCE, "capacity", f"head_chunk_memory_{tag}.json"), "w"), indent=1)
