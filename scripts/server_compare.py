"""Compare the server's responses (server/*.json) with the reference outputs (reference/*.npz) for the same inputs.

Run from the evidence directory:  python scripts/server_compare.py   (numpy only)
Writes parity/server_vs_reference.json.
"""
import base64, io, json
import numpy as np

FIELDS = dict(keypoints_3d=("pred_keypoints_3d", 1000, "mm"), keypoints_2d=("pred_keypoints_2d", 1, "px"), camera_translation=("pred_cam_t", 1000, "mm"),
              global_rotation=("global_rot", 1, "rad"), body_pose=("body_pose_params", 1, ""), hand_pose=("hand_pose_params", 1, ""),
              shape=("shape_params", 1, ""), scale=("scale_params", 1, ""), focal_length=("focal_length", 1, "px"), box=("bbox", 1, "px"))


def bodies(name):
    response = json.load(open(f"server/{name}.json"))
    return response, {(f["frame_index"], b["id"]): b for f in response["frames"] for b in f["bodies"]}


def versus_reference(name, reference_name):
    response, rows = bodies(name)
    ref = np.load(f"reference/{reference_name}.npz")
    assert len(rows) == len(ref["id"]), (name, len(rows), len(ref["id"]))
    out = {"bodies": len(rows)}
    for key, (ref_key, factor, unit) in FIELDS.items():
        d = np.concatenate([np.ravel(np.abs(np.array(rows[(int(f), int(i))][key], np.float64) - ref[ref_key][n].astype(np.float64)) * factor)
                            for n, (f, i) in enumerate(zip(ref["frame_index"], ref["id"]))])
        out[key] = {"max": float(d.max()), "mean": float(d.mean()), "unit": unit}
    return out


def same(a, b, keys=("keypoints_3d", "keypoints_2d", "camera_translation")):
    _, rows_a = bodies(a); _, rows_b = bodies(b)
    assert rows_a.keys() == rows_b.keys()
    return {k: float(max(np.abs(np.array(rows_a[key][k]) - np.array(rows_b[key][k])).max() for key in rows_a)) for k in keys}


R = {"units": "keypoints_3d and camera_translation in mm, keypoints_2d, focal_length and box in px, parameters in their own units"}
for name in ("boxes_default", "masks_default", "masks_intrinsics", "boxes_single_intrinsics"):
    R[f"{name} vs reference"] = versus_reference(name, name)
R["masks_intrinsics_vertices (JSON part) vs reference"] = versus_reference("masks_intrinsics_vertices", "masks_intrinsics")
R["still image vs reference on the same image"] = versus_reference("still", "still")

response, rows = bodies("masks_intrinsics_vertices")
z = np.load(io.BytesIO(base64.b64decode(response["vertices"])))
ref = np.load("reference/masks_intrinsics.npz")
assert (z["frame_index"] == ref["frame_index"]).all() and (z["id"] == ref["id"]).all()
api, exact = z["vertices"], ref["pred_vertices"]
rounded = exact.astype(np.float16)
R["meshes"] = {
    "npz_entries": {k: [list(z[k].shape), str(z[k].dtype)] for k in z.files},
    "api float16 vertices vs reference float32 vertices (mm)": {"max": float(np.abs(api.astype(np.float64) - exact).max() * 1000), "mean": float(np.abs(api.astype(np.float64) - exact).mean() * 1000)},
    "float16 rounding alone: reference rounded to float16 vs reference (mm)": {"max": float(np.abs(rounded.astype(np.float64) - exact).max() * 1000), "mean": float(np.abs(rounded.astype(np.float64) - exact).mean() * 1000)},
    "api float16 vertices vs reference rounded to float16": {"values": int(api.size), "differing_values": int((api != rounded).sum()),
                                                             "max_mm": float(np.abs(api.astype(np.float64) - rounded.astype(np.float64)).max() * 1000)},
    "vertices_abs_max_m": float(np.abs(exact).max()),
}
R["concurrent vs sequential (max abs; m, px, m)"] = {f"repetition {i}": {"masks_default": same(f"concurrent_masks_default_{i}", "masks_default"),
                                                    "boxes_single_intrinsics": same(f"concurrent_boxes_single_intrinsics_{i}", "boxes_single_intrinsics")} for i in range(3)}
_, video_rows = bodies("masks_default"); still_response, still_rows = bodies("still")
R["still image vs frame 40 of the video request (max abs; m, px, m)"] = {k: float(max(np.abs(np.array(still_rows[(0, i)][k]) - np.array(video_rows[(40, i)][k])).max() for i in (0, 1)))
                                                                        for k in ("keypoints_3d", "keypoints_2d", "camera_translation")}
R["still image response"] = {k: still_response[k] for k in ("width", "height", "num_frames", "fps")}
Ks = json.load(open("inputs/intrinsics_per_frame.json"))
_, rows = bodies("masks_intrinsics")
R["reprojection of keypoints_3d + camera_translation with the request's K vs keypoints_2d (max px)"] = float(max(
    np.abs((np.array(Ks[f]) @ ((p := np.array(b["keypoints_3d"]) + np.array(b["camera_translation"])) / p[:, 2:]).T).T[:, :2] - np.array(b["keypoints_2d"])).max()
    for (f, _), b in rows.items()))
response, rows = bodies("degenerate_boxes")
R["degenerate boxes"] = {str(k): {"box": b["box"], "camera_translation": b["camera_translation"], "all_finite": bool(np.isfinite(np.array(b["keypoints_3d"])).all())} for k, b in rows.items()}
t = [line.split("\t") for line in open("server/timings.tsv").read().splitlines()[1:]]
timing = {}
for name in sorted({row[0] for row in t}):
    s = [float(row[3]) for row in t if row[0] == name]
    timing[name] = {"repetitions": len(s), "seconds_median": float(np.median(s)), "seconds_min": min(s), "seconds_max": max(s), "http": sorted({row[2] for row in t if row[0] == name}),
                    "response_bytes": int([row[4] for row in t if row[0] == name][0])}
R["request timings (curl time_total)"] = timing
json.dump(R, open("parity/server_vs_reference.json", "w"), indent=1)
for k, v in R.items():
    if isinstance(v, dict) and "keypoints_3d" in v and isinstance(v["keypoints_3d"], dict):
        print(f"{k}: n={v['bodies']} kp3d mm {v['keypoints_3d']['max']:.5f}/{v['keypoints_3d']['mean']:.5f}  kp2d px {v['keypoints_2d']['max']:.5f}  cam_t mm {v['camera_translation']['max']:.5f}  "
              f"rot {v['global_rotation']['max']:.1e} pose {v['body_pose']['max']:.1e} hand {v['hand_pose']['max']:.1e} shape {v['shape']['max']:.1e} scale {v['scale']['max']:.1e}")
print(json.dumps({k: v for k, v in R.items() if k.startswith(("meshes", "concurrent", "still", "reprojection", "degenerate"))}, indent=1)[:3000])
print(json.dumps(timing, indent=1))
