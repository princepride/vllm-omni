"""Statistics behind the caveats in the documentation, from the server's responses on the park clip.

1. Focal length: the same boxes reconstructed with the default focal length (image diagonal, 960.5 px) and with the
   estimated one (629.4 px): how the distance and the pose change.
2. Frame-to-frame jitter: for each person, the distance of the hip midpoint (camera coordinates) from the midpoint
   of its positions on the previous and next frame, over all runs of three consecutive frames; also split by
   whether the person's box lies inside the frame or touches its border (the person is cut off).
Run from the evidence directory:  python scripts/server_stats.py   (numpy only). Writes parity/server_stats.json.
"""
import json
import numpy as np


W, H = 480, 832


def bodies(name):
    response = json.load(open(f"server/{name}.json"))
    return {(f["frame_index"], b["id"]): b for f in response["frames"] for b in f["bodies"]}


a, b = bodies("boxes_default"), bodies("boxes_single_intrinsics")
fa, fb = np.array([a[k]["focal_length"] for k in a]), np.array([b[k]["focal_length"] for k in a])
za, zb = np.array([a[k]["camera_translation"][2] for k in a]), np.array([b[k]["camera_translation"][2] for k in a])
ratio = (za / zb) / (fa / fb)
body = slice(0, 21)
mpjpe = np.array([np.linalg.norm(np.array(a[k]["keypoints_3d"])[body] - np.array(b[k]["keypoints_3d"])[body], axis=1).mean() for k in a]) * 1000
d2 = np.array([np.linalg.norm(np.array(a[k]["keypoints_2d"])[body] - np.array(b[k]["keypoints_2d"])[body], axis=1).mean() for k in a])
R = {"focal length": {"bodies": len(a), "focal_default_px": float(fa[0]), "focal_estimated_px": float(fb[0]), "focal_ratio": float(fa[0] / fb[0]),
                      "distance_ratio_over_focal_ratio": {"mean": float(ratio.mean()), "min": float(ratio.min()), "max": float(ratio.max())},
                      "root_relative_body_keypoints_mean_distance_mm": {"mean": float(mpjpe.mean()), "median": float(np.median(mpjpe)), "max": float(mpjpe.max())},
                      "body_keypoints_2d_mean_distance_px": {"mean": float(d2.mean()), "median": float(np.median(d2)), "max": float(d2.max())}}}
jitter = {}
for name in ("masks_intrinsics", "boxes_single_intrinsics"):
    rows = bodies(name)
    hip = {k: np.array(v["keypoints_3d"])[[9, 10]].mean(0) + np.array(v["camera_translation"]) for k, v in rows.items()}
    per_person = {}
    for person in sorted({i for _, i in rows}):
        dev = np.array([hip[(f, person)] - (hip[(f - 1, person)] + hip[(f + 1, person)]) / 2 for f, i in rows if i == person and (f - 1, person) in hip and (f + 1, person) in hip])
        norm = np.linalg.norm(dev, axis=1)
        middle = [f for f, i in rows if i == person and (f - 1, person) in hip and (f + 1, person) in hip]
        inside = np.array([rows[(f, person)]["box"][0] > 2 and rows[(f, person)]["box"][1] > 2 and rows[(f, person)]["box"][2] < W - 3 and rows[(f, person)]["box"][3] < H - 3 for f in middle])
        split = {label: {"triples": int(sel.sum()), "deviation_mm_median": float(np.median(norm[sel]) * 1000), "deviation_mm_p95": float(np.percentile(norm[sel], 95) * 1000),
                         "deviation_mm_max": float(norm[sel].max() * 1000), "worst_frame": int(np.array(middle)[sel][norm[sel].argmax()])}
                 for label, sel in (("box inside the frame", inside), ("box touching the frame border", ~inside)) if sel.any()}
        per_person[f"id {person}"] = {"triples": len(dev), "deviation_mm_median": float(np.median(norm) * 1000), "deviation_mm_p95": float(np.percentile(norm, 95) * 1000),
                                      "deviation_mm_max": float(norm.max() * 1000), "along_z_mm_median": float(np.median(np.abs(dev[:, 2])) * 1000),
                                      "distance_m_min": float(min(hip[k][2] for k in hip if k[1] == person)), "distance_m_max": float(max(hip[k][2] for k in hip if k[1] == person)), **split}
    jitter[name] = per_person
R["frame-to-frame jitter of the hip midpoint"] = jitter
json.dump(R, open("parity/server_stats.json", "w"), indent=1)
print(json.dumps(R, indent=1))
