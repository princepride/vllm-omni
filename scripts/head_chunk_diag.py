"""How the depth head's result depends on how many views it decodes together, above input_size 504.

The port decodes fewer views per chunk than the reference's 8 when a chunk would exceed
8 x 504 x 504 pixels. This script runs the port's head on the same encoder features with chunk
sizes 1, 2, the port's own choice, 4, 8 (the reference's) and all views at once, with TF32
convolutions enabled (PyTorch's default) and disabled, and reports each against chunk size 1.

Usage: env_omni.sh head_chunk_diag.py <tag> <input_size>
Writes parity/head_chunk_<input_size>_<tag>.json.
"""

from __future__ import annotations

import json
import os
import sys

import torch

import common
from vllm_omni.diffusion.models.depth_anything_3 import da3_model as M
from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P

tag, input_size = sys.argv[1], int(sys.argv[2])
pipe, _ = common.load_port(common.REPOS[tag], torch.float32)
pipe = pipe.to("cuda").eval()
DEFAULT_SIZE, DEFAULT_PIXELS = M.HEAD_CHUNK_SIZE, M.HEAD_CHUNK_PIXELS
result = {"repo": common.REPOS[tag], "input_size": input_size, "environment": common.environment(), "clips": {}}
for clip in common.CLIPS:
    frames = common.decode(clip)[:: common.STRIDES["parity"][clip]]
    sizes = P.network_sizes(*frames[0].shape[:2], input_size)
    x = torch.stack([P.preprocess(frame, sizes) for frame in frames]).cuda()[None]
    height, width = x.shape[-2:]
    own_chunk = min(DEFAULT_SIZE, max(1, DEFAULT_PIXELS // (height * width)))
    entry = {"views": len(frames), "network_hw": [height, width], "port_chunk_size": own_chunk,
             "bytes_of_one_float32_128_channel_map_per_view": 128 * height * width * 4, "tf32": {}}
    for tf32 in (True, False):
        torch.backends.cudnn.allow_tf32 = tf32
        with torch.inference_mode():
            features = [tokens.float() for tokens, _ in pipe.model.backbone(x)]
            outputs = {}
            for chunk in sorted({1, 2, own_chunk, 4, 8, len(frames)}):
                M.HEAD_CHUNK_SIZE, M.HEAD_CHUNK_PIXELS = chunk, 10**15
                outputs[chunk] = pipe.model.head(features, height, width)[0][0]
            M.HEAD_CHUNK_SIZE, M.HEAD_CHUNK_PIXELS = DEFAULT_SIZE, DEFAULT_PIXELS
        rows = {}
        for chunk, depth in outputs.items():
            relative = (depth - outputs[1]).abs() / outputs[1]
            per_view = relative.flatten(1).max(dim=1).values
            rows[str(chunk)] = {"max_rel_vs_chunk_1": relative.max().item(), "mean_rel_vs_chunk_1": relative.mean().item(),
                                "views_above_1e-2": [i for i, v in enumerate(per_view.tolist()) if v > 1e-2]}
        entry["tf32"]["enabled" if tf32 else "disabled"] = rows
        print(clip, f"{height}x{width}", "tf32", tf32, {k: (f"{v['max_rel_vs_chunk_1']:.1e}", len(v["views_above_1e-2"])) for k, v in rows.items()}, flush=True)
        del outputs, features
        torch.cuda.empty_cache()
    result["clips"][clip] = entry
json.dump(result, open(os.path.join(common.EVIDENCE, "parity", f"head_chunk_{input_size}_{tag}.json"), "w"), indent=1)
