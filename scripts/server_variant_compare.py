"""Compare the two responses of a server variant (server_<name>/) with the BF16 reference outputs.

Run from the evidence directory:  python scripts/server_variant_compare.py <name>   (numpy only)
Writes parity/server_<name>_vs_reference.json.
"""
import json, sys
import numpy as np

FIELDS = dict(keypoints_3d=("pred_keypoints_3d", 1000, "mm"), keypoints_2d=("pred_keypoints_2d", 1, "px"), camera_translation=("pred_cam_t", 1000, "mm"),
              global_rotation=("global_rot", 1, "rad"), body_pose=("body_pose_params", 1, ""), hand_pose=("hand_pose_params", 1, ""),
              shape=("shape_params", 1, ""), scale=("scale_params", 1, ""), focal_length=("focal_length", 1, "px"), box=("bbox", 1, "px"))
name = sys.argv[1]
out = {"server": open(f"server_{name}/command.txt").read().strip(), "reference": "reference/<request>.npz (BF16 backbone)"}
for request in ("boxes_default", "masks_default"):
    response = json.load(open(f"server_{name}/{request}.json"))
    rows = {(f["frame_index"], b["id"]): b for f in response["frames"] for b in f["bodies"]}
    ref = np.load(f"reference/{request}.npz")
    assert len(rows) == len(ref["id"])
    result = {"bodies": len(rows)}
    for key, (ref_key, factor, unit) in FIELDS.items():
        d = np.concatenate([np.ravel(np.abs(np.array(rows[(int(f), int(i))][key], np.float64) - ref[ref_key][n].astype(np.float64)) * factor)
                            for n, (f, i) in enumerate(zip(ref["frame_index"], ref["id"]))])
        result[key] = {"max": float(d.max()), "mean": float(d.mean()), "unit": unit}
    out[f"{request} vs reference"] = result
json.dump(out, open(f"parity/server_{name}_vs_reference.json", "w"), indent=1)
print(json.dumps(out, indent=1))
