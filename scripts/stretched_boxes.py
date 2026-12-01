"""Tracker boxes stretched by stray mask pixels: how often, what they do to the body, and the client-side remedy.

SAM 3 reports the box of the whole mask. For every instance of inputs/frames.json this script computes the box of the
mask's largest connected component (inclusive pixel coordinates, like SAM 3's) and calls an instance "stretched" when
that box and the given box overlap by less than IOU_STRETCHED. It then sends two requests again with the stretched
boxes replaced by the main-component boxes (this is what a client can do): the one with masks and per-frame
intrinsics, and the one with boxes only (use_masks=false, default intrinsics). For each it compares the two answers
of the server on the stretched instances:
  * how far the hip midpoint (camera coordinates) moves,
  * for both answers, the deviation of the hip midpoint from the midpoint of its positions on the previous and next
    frame (the answers with given boxes are server/masks_intrinsics.json and server/boxes_default.json).
Run from the evidence directory against a running server:  python scripts/stretched_boxes.py [port]   (numpy, cv2)
Writes inputs/frames_main_component_boxes.json, server/masks_intrinsics_main_component_boxes.json,
server/boxes_default_main_component_boxes.json and parity/stretched_boxes.json.
"""
import json, subprocess, sys
import cv2
import numpy as np

PORT = sys.argv[1] if len(sys.argv) > 1 else "8432"
IOU_STRETCHED = 0.9


def decode(rle):
    h, w = rle["size"]
    flat = np.zeros(h * w, np.uint8)
    position = 0
    for i, count in enumerate(rle["counts"]):
        if i % 2:
            flat[position:position + count] = 1
        position += count
    return flat.reshape((w, h)).T


def iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


frames = json.load(open("inputs/frames.json"))
stretched, whole_mask_box, instances = {}, 0, 0
for frame in frames:
    for instance in frame["instances"]:
        instances += 1
        mask = decode(instance["mask"])
        ys, xs = np.nonzero(mask)
        whole_mask_box += [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())] == instance["box"]
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        x, y, w, h, area = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
        main = [float(x), float(y), float(x + w - 1), float(y + h - 1)]
        overlap = iou(instance["box"], main)
        if overlap < IOU_STRETCHED:
            stretched[(frame["frame_index"], instance["id"])] = {"given_box": instance["box"], "main_component_box": main, "iou": overlap, "components": count - 1,
                                                                 "pixels_outside_main_component": int(mask.sum() - area)}
            instance["box"] = main
json.dump(frames, open("inputs/frames_main_component_boxes.json", "w"))
VARIANTS = {"masks_intrinsics": ["-F", "intrinsics=<inputs/intrinsics_per_frame.json"], "boxes_default": ["-F", "use_masks=false"]}
for name, options in VARIANTS.items():
    subprocess.run(["curl", "-sf", "-o", f"server/{name}_main_component_boxes.json", f"http://127.0.0.1:{PORT}/v1/videos/bodies",
                    "-F", "video=@inputs/park-two-people-dog.mp4", "-F", "frames=@inputs/frames_main_component_boxes.json;type=application/json", *options], check=True)


def hips(name):
    response = json.load(open(f"server/{name}.json"))
    return {(f["frame_index"], b["id"]): np.array(b["keypoints_3d"])[[9, 10]].mean(0) + np.array(b["camera_translation"]) for f in response["frames"] for b in f["bodies"]}


def deviation(hip, key):
    f, person = key
    if (f - 1, person) not in hip or (f + 1, person) not in hip:
        return None
    return float(np.linalg.norm(hip[key] - (hip[(f - 1, person)] + hip[(f + 1, person)]) / 2) * 1000)


def summary(values):
    values = np.array([v for v in values if v is not None])
    return {"count": int(len(values)), "median_mm": float(np.median(values)), "p95_mm": float(np.percentile(values, 95)), "max_mm": float(values.max())}


out = {"instances": instances, "instances_whose_box_is_the_box_of_the_whole_mask": int(whole_mask_box), "iou_below_which_a_box_counts_as_stretched": IOU_STRETCHED,
       "stretched_instances": len(stretched), "stretched_instances_with_iou_below_0.5": sum(v["iou"] < 0.5 for v in stretched.values()),
       "stretched_frames_per_person": {str(p): sorted(f for f, i in stretched if i == p) for p in sorted({i for _, i in stretched})}, "requests": {}}
for name in VARIANTS:
    given, remedied = hips(name), hips(f"{name}_main_component_boxes")
    unchanged = [key for key in given if key not in stretched]
    out["requests"][name] = {
        "hip_midpoint_moved_by_the_remedy_on_stretched_instances": summary([float(np.linalg.norm(given[k] - remedied[k]) * 1000) for k in stretched]),
        "hip_midpoint_moved_on_all_other_instances": summary([float(np.linalg.norm(given[k] - remedied[k]) * 1000) for k in unchanged]),
        "deviation_from_neighbouring_frames_on_stretched_instances": {"given_boxes": summary([deviation(given, k) for k in stretched]),
                                                                      "main_component_boxes": summary([deviation(remedied, k) for k in stretched])},
        "deviation_from_neighbouring_frames_on_all_instances": {"given_boxes": summary([deviation(given, k) for k in given]),
                                                                "main_component_boxes": summary([deviation(remedied, k) for k in remedied])},
        "per_stretched_instance": [{"frame_index": f, "id": i, **v, "hip_moved_mm": float(np.linalg.norm(given[(f, i)] - remedied[(f, i)]) * 1000),
                                    "deviation_given_mm": deviation(given, (f, i)), "deviation_main_component_mm": deviation(remedied, (f, i))} for (f, i), v in sorted(stretched.items())]}
json.dump(out, open("parity/stretched_boxes.json", "w"), indent=1)
for request in out["requests"].values():
    request.pop("per_stretched_instance")
print(json.dumps(out, indent=1))
