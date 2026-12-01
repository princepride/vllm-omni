"""Run Depth Anything 3 offline through Omni.generate, as docs/serving/video_depth_api.md describes.

One video file path in multi_modal_data["video"], options in OmniDiffusionSamplingParams.extra_args.
Saves the returned payload (depth, confidence, cameras) and a summary.

Usage: env_omni.sh offline_generate.py <tag> <clip> <frame_stride>
Writes offline/offline_<tag>_<clip>.{npz,json}.
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

import common

if __name__ == "__main__":
    from vllm_omni.entrypoints.omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    tag, clip, stride = sys.argv[1], sys.argv[2], int(sys.argv[3])
    repo = common.REPOS[tag]
    start = time.perf_counter()
    omni = Omni(model=repo)
    load_seconds = time.perf_counter() - start
    prompt = {"prompt": "", "multi_modal_data": {"video": common.CLIPS[clip]}}
    start = time.perf_counter()
    outputs = omni.generate(prompt, OmniDiffusionSamplingParams(extra_args={"frame_stride": stride}))
    outputs = list(outputs) if not isinstance(outputs, list) else outputs
    seconds = time.perf_counter() - start
    payload, found_at = None, None
    for index, output in enumerate(outputs):
        nested = getattr(output, "request_output", None)
        candidates = [(f"outputs[{index}].multimodal_output", output)]
        candidates += [(f"outputs[{index}].request_output[{j}].multimodal_output", inner) for j, inner in enumerate(nested if isinstance(nested, list) else [])]
        for where, candidate in candidates:
            multimodal = getattr(candidate, "multimodal_output", None)
            if payload is None and isinstance(multimodal, dict) and "video_depth" in multimodal:
                payload, found_at = multimodal["video_depth"], where + '["video_depth"]'
    assert payload is not None, f"no video_depth payload in {outputs!r}"[:2000]
    cameras = payload["cameras"]
    out = os.path.join(common.EVIDENCE, "offline", f"offline_{tag}_{clip}")
    np.savez_compressed(out + ".npz", depth=payload["depth"], conf=payload["conf"], intrinsics=np.asarray(cameras["intrinsics"]),
                        extrinsics=np.asarray(cameras["extrinsics"]), frame_indices=np.asarray(payload["frame_indices"]))
    summary = {"repo": repo, "snapshot": os.path.basename(common.snapshot(repo)), "clip": clip, "call": "Omni(model=repo).generate(prompt, OmniDiffusionSamplingParams(extra_args={'frame_stride': %d}))" % stride,
               "number_of_outputs": len(outputs), "payload_found_at": found_at, "load_seconds": load_seconds, "generate_seconds": seconds, "payload_keys": sorted(payload),
               "fields": {key: payload[key] for key in ("fps", "width", "height", "num_frames", "frame_indices", "metric", "inverse")},
               "depth": {"shape": list(payload["depth"].shape), "dtype": str(payload["depth"].dtype), "min": float(payload["depth"].min()), "max": float(payload["depth"].max())},
               "conf": {"shape": list(payload["conf"].shape), "dtype": str(payload["conf"].dtype)},
               "convention": cameras["convention"], "extrinsics_first": np.asarray(cameras["extrinsics"])[0].tolist(),
               "intrinsics_first": np.asarray(cameras["intrinsics"])[0].tolist(), "environment": common.environment()}
    json.dump(summary, open(out + ".json", "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "environment"}, indent=1))
    close = getattr(omni, "close", None) or getattr(omni, "shutdown", None)
    if callable(close):
        close()
