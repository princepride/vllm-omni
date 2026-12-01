"""Reference outputs for the requests of server_requests.sh: upstream SAM3DBodyEstimator.process_one_image,
inference_type="body", one call per frame with all people of the frame, same boxes, masks and intrinsics.
Run from the evidence directory with the probe's venv:  <probe>/venv/bin/python scripts/reference_run.py
Writes reference/<config>.npz (and reference/still.npz), vertices only for masks_intrinsics (float32).
"""
import contextlib, io, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import reference_common as R
import numpy as np, torch

C, model, cfg, est = R.load_reference()
frames = R.clip_frames()
KEYS = ["bbox", "focal_length", "pred_keypoints_3d", "pred_keypoints_2d", "pred_cam_t", "global_rot", "body_pose_params",
        "hand_pose_params", "shape_params", "scale_params"]


def run(images, frames_json, use_masks, intrinsics_path, with_vertices):
    rows = {k: [] for k in KEYS + ["frame_index", "id"] + (["pred_vertices"] if with_vertices else [])}
    for index, (ids, boxes, masks) in R.people(frames_json, use_masks).items():
        K = R.intrinsics(intrinsics_path, index)
        with contextlib.redirect_stdout(io.StringIO()):
            out = est.process_one_image(images[index], bboxes=boxes, masks=masks, cam_int=None if K is None else torch.from_numpy(K), inference_type="body")
        for person, o in zip(ids, out):
            rows["frame_index"].append(index); rows["id"].append(person)
            for k in KEYS + (["pred_vertices"] if with_vertices else []):
                rows[k].append(np.asarray(o[k], np.float32))
    return {k: np.stack(v) if k not in ("frame_index", "id") else np.array(v, np.int32) for k, v in rows.items()}


os.makedirs("reference", exist_ok=True)
for name, (use_masks, K) in R.CONFIGS.items():
    out = run(frames, "inputs/frames.json", use_masks, K, with_vertices=name == "masks_intrinsics")
    np.savez_compressed(f"reference/{name}.npz", **out)
    print(name, {k: v.shape for k, v in out.items() if k in ("id", "pred_keypoints_3d", "pred_vertices")}, flush=True)
import cv2
still = cv2.cvtColor(cv2.imread("inputs/park_frame_040.png"), cv2.COLOR_BGR2RGB)
out = run([still], "inputs/frames_still.json", True, None, with_vertices=False)
np.savez_compressed("reference/still.npz", **out)
print("still", out["pred_keypoints_3d"].shape, "faces", est.faces.shape)
json.dump({"reference_commit": "b5c765a0d89d789985e186d396315e7590887b94", "checkpoint_snapshot": C.SNAP, "torch": torch.__version__,
           "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(), "backbone_dtype": str(model.backbone_dtype),
           "gpu": torch.cuda.get_device_name(0)}, open("reference/reference_run_meta.json", "w"), indent=1)
