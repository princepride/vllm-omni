"""Does the number of crops per forward change a body? Park clip, all 211 instances, with and without masks.

The pipeline's estimate() is run with the production chunk size (64) and compared with every crop reconstructed in
a forward of its own, and with forwards of 8 and 128 crops. The chunk size is the only thing varied; it is varied by
calling Sam3DBodyPipeline._reconstruct on slices of the same crops, not by changing a constant.
Also: the same request twice (repeat noise).
Run from the evidence directory:  PYTHONPATH=<worktree> python scripts/batch_invariance.py
Writes parity/batch_invariance.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np, torch
pipe = P.build_pipeline()
frames = P.clip_frames()
KEYS = (("keypoints_3d", 1000, "mm"), ("camera_translation", 1000, "mm"), ("keypoints_2d", 1, "px"))
out = {"meta": {"commit": os.environ.get("VLLM_OMNI_COMMIT"), **P.environment()}}


def per_chunk(crops, size):
    parts = [pipe._reconstruct(crops[i:i + size], False) for i in range(0, len(crops), size)]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


for config in ("boxes_default", "masks_default"):
    prompts, K, use_masks = P.request(config)
    produced = pipe.estimate(frames, prompts, K, use_masks=use_masks)
    again = pipe.estimate(frames, prompts, K, use_masks=use_masks)
    from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import default_intrinsics
    Kd = default_intrinsics(frames.shape[2], frames.shape[1])
    crops = [pipe._crop(frames[index], index, prompt, Kd, use_masks) for index, people in prompts.items() for prompt in people]
    single = per_chunk(crops, 1)
    rows = {"bodies": len(crops)}
    for name, other in (("production estimate (chunks of 64) vs single crops", produced), ("same request repeated", None),
                        ("chunks of 8 vs single crops", per_chunk(crops, 8)), ("chunks of 128 vs single crops", per_chunk(crops, 128))):
        a, b = (produced, again) if other is None else (other, single)
        rows[name] = {f"{k}_max_{unit}": float(np.abs(a[k].astype(np.float64) - b[k]).max() * s) for k, s, unit in KEYS}
        if name.startswith("production"):
            d = np.abs(a["keypoints_3d"].astype(np.float64) - b["keypoints_3d"]).reshape(len(crops), -1).max(1) * 1000
            rows[name]["keypoints_3d_max_mm_per_forward"] = {f"crops {i}-{min(i + 63, len(crops) - 1)}": float(d[i:i + 64].max()) for i in range(0, len(crops), 64)}
    out[config] = rows
    print(config, json.dumps(rows, indent=1), flush=True)
os.makedirs("parity", exist_ok=True)
json.dump(out, open("parity/batch_invariance.json", "w"), indent=1)
