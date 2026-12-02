"""Compare saved server responses with the upstream reference run on the same decoded frames.

The reference network runs under FP16 autocast (the precision the server uses) on the frames the
request sampled, decoded with PyAV like the server does, with vllm_omni imported first so both
use the same attention kernel. Its raw outputs are saved; cameras are re-anchored to the first
view and intrinsics scaled to the returned resolution before comparison, and depth and confidence
are resized like the server resizes them (bilinear, half-pixel centers).

Usage: env_ref.sh server_compare.py <tag>
Writes server/<tag>/{<clip>_default_reference_cameras.npz, <clip>_stride<k>_reference.npz, comparison.json}.
"""

from __future__ import annotations

import io
import json
import os
import sys

import av
import numpy as np
import pybase64 as base64
import torch
import torch.nn.functional as F

import common

DepthAnything3 = common.import_reference()
import vllm_omni  # noqa: E402,F401

tag = sys.argv[1]
repo = common.REPOS[os.environ.get("DA3_REPO_TAG", tag)]
PRECISION = os.environ.get("DA3_REF_PRECISION", "fp16")
REF_DTYPE = {"fp16": torch.float16, "fp32": None}[PRECISION]
OUT = os.path.join(common.EVIDENCE, "server", tag)
reference = DepthAnything3.from_pretrained(repo).to("cuda").eval()


def run_reference(frames: list[np.ndarray], dtype) -> dict[str, np.ndarray]:
    inputs, _, _ = reference.input_processor(frames, None, None, 504, "upper_bound_resize")
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        out = reference.model(inputs.to("cuda")[None].float())
    return {"depth": out["depth"][0].float().cpu().numpy(), "conf": out["depth_conf"][0].float().cpu().numpy(),
            "extrinsics": out["extrinsics"][0].float().cpu().numpy(), "intrinsics": out["intrinsics"][0].float().cpu().numpy()}


def resized(maps: np.ndarray, height: int, width: int) -> np.ndarray:
    return F.interpolate(torch.from_numpy(maps)[:, None].float(), size=(height, width), mode="bilinear", align_corners=False)[:, 0].numpy()


def cameras_at(ref: dict, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    network_h, network_w = ref["depth"].shape[1:]
    intrinsics = ref["intrinsics"].astype(np.float64).copy()
    intrinsics[:, 0] *= width / network_w
    intrinsics[:, 1] *= height / network_h
    return intrinsics, common.anchor(ref["extrinsics"])


def camera_comparison(body: dict, ref: dict) -> dict:
    k, e = np.array(body["cameras"]["intrinsics"]), np.array(body["cameras"]["extrinsics"])
    rk, re = cameras_at(ref, body["height"], body["width"])
    focal = (np.abs(k - rk)[:, [0, 1], [0, 1]] / rk[:, [0, 1], [0, 1]]).max()
    # The server sets view 0 to exactly [I | 0]; the re-anchored reference has R0 R0^T there, which
    # equals the identity only up to float32 rounding of R0. The other views are compared as they are.
    return {"intrinsics_max_abs": float(np.abs(k - rk).max()), "focal_max_rel": float(focal), "extrinsics_max_abs": float(np.abs(e - re).max()),
            "extrinsics_max_abs_excluding_first_view": float(np.abs(e[1:] - re[1:]).max()),
            "reference_first_view_distance_from_identity": float(np.abs(re[0] - np.eye(3, 4)).max()),
            "extrinsics_first_is_exact_identity": bool((e[0] == np.eye(3, 4)).all()),
            "rotation_orthonormality_max_error": float(np.abs(e[:, :, :3] @ e[:, :, :3].transpose(0, 2, 1) - np.eye(3)).max()),
            "principal_point": [float(k[0, 0, 2]), float(k[0, 1, 2])], "reference_view_of_reference_run": common.reference_view(ref["extrinsics"])}


def motion(body: dict, median_depth: float | None) -> dict:
    k, e = np.array(body["cameras"]["intrinsics"]), np.array(body["cameras"]["extrinsics"])
    centers = -np.einsum("nji,nj->ni", e[:, :, :3], e[:, :, 3])
    steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
    relative = e[1:, :, :3] @ e[:-1, :, :3].transpose(0, 2, 1)
    from_first = common.rotation_angle_deg(e[:, :, :3])
    out = {"views": len(e), "path_length": float(steps.sum()), "max_center_distance_from_first_view": float(np.linalg.norm(centers, axis=1).max()),
           "step_median": float(np.median(steps)), "step_max": float(steps.max()), "rotation_first_to_last_deg": float(from_first[-1]),
           "rotation_max_from_first_view_deg": float(from_first.max()), "rotation_step_median_deg": float(np.median(common.rotation_angle_deg(relative))),
           "rotation_step_max_deg": float(common.rotation_angle_deg(relative).max()),
           "fx_mean": float(k[:, 0, 0].mean()), "fy_mean": float(k[:, 1, 1].mean()), "fy_over_fx_mean": float((k[:, 1, 1] / k[:, 0, 0]).mean())}
    if median_depth is not None:
        out["median_depth_all_returned_maps"] = median_depth
        out["max_center_distance_over_median_depth"] = out["max_center_distance_from_first_view"] / median_depth
    return out


result = {"repo": repo, "snapshot": os.path.basename(common.snapshot(repo)), "reference_precision": {"fp16": "FP16 autocast, heads FP32 (reference.model under torch.autocast)", "fp32": "FP32"}[PRECISION],
          "environment": common.environment(), "clips": {}}
for clip in common.CLIPS:
    frames = common.decode(clip)
    entry = {}

    # Default request: depth video and cameras.
    body = json.load(open(os.path.join(OUT, f"{clip}_default.json")))
    indices = body["frame_indices"]
    ref = run_reference([frames[i] for i in indices], REF_DTYPE)
    np.savez_compressed(os.path.join(OUT, f"{clip}_default_reference_cameras.npz"), extrinsics=ref["extrinsics"], intrinsics=ref["intrinsics"],
                        network_hw=np.array(ref["depth"].shape[1:]), frame_indices=np.array(indices))
    height, width = body["height"], body["width"]
    ref_depth = resized(ref["depth"], height, width).astype(np.float16)
    low, high = float(ref_depth.min()), float(ref_depth.max())
    with av.open(io.BytesIO(base64.b64decode(body["video"]))) as container:
        video = np.stack([frame.to_ndarray(format="gray")[:height, :width] for frame in container.decode(video=0)])
    expected = ((ref_depth.astype(np.float32) - low) * (255.0 / (high - low))).astype(np.uint8)
    gray_error = np.abs(video.astype(np.int16) - expected.astype(np.int16))
    entry["default"] = {
        "response_file": f"{clip}_default.json", "frame_indices_first_last": [indices[0], indices[-1]], "frame_stride": indices[1] - indices[0],
        "fields": {key: body[key] for key in ("width", "height", "num_frames", "fps", "metric", "inverse", "depth_min", "depth_max")},
        "raw_depth_in_response": body["depth"] is not None,
        "cameras_vs_reference": camera_comparison(body, ref),
        "depth_range_vs_reference": {"reference_min": low, "reference_max": high, "response_min": body["depth_min"], "response_max": body["depth_max"]},
        "depth_video_vs_reference_rendering": {"frames": int(len(video)), "mean_abs_gray_levels": float(gray_error.mean()),
                                               "p99_abs_gray_levels": float(np.percentile(gray_error, 99)),
                                               "psnr_db": float(10 * np.log10(255.0**2 / np.mean(gray_error.astype(np.float64) ** 2)))},
        "camera_motion": motion(body, float(np.median(ref_depth.astype(np.float32)))),
    }

    # Strided request with raw depth and confidence.
    stride = common.STRIDES["raw"][clip]
    body = json.load(open(os.path.join(OUT, f"{clip}_stride{stride}_raw.json")))
    indices = body["frame_indices"]
    arrays = np.load(io.BytesIO(base64.b64decode(body["depth"])))
    depth, conf = arrays["depth"], arrays["conf"]
    sampled = [frames[i] for i in indices]
    ref = run_reference(sampled, REF_DTYPE)
    np.savez_compressed(os.path.join(OUT, f"{clip}_stride{stride}_reference.npz"), depth=ref["depth"].astype(np.float16), conf=ref["conf"].astype(np.float16),
                        extrinsics=ref["extrinsics"], intrinsics=ref["intrinsics"], frame_indices=np.array(indices))
    height, width = body["height"], body["width"]
    comparison = {"response_file": f"{clip}_stride{stride}_raw.json", "frame_indices": indices, "npz_entries": list(arrays.files),
                  "depth_shape": list(depth.shape), "depth_dtype": str(depth.dtype), "conf_dtype": str(conf.dtype),
                  "cameras_vs_reference": camera_comparison(body, ref), "camera_motion": motion(body, float(np.median(depth.astype(np.float32))))}
    for name, served, target in (("depth", depth, ref["depth"]), ("conf", conf, ref["conf"])):
        target = resized(target, height, width)
        served = served.astype(np.float32)
        relative = np.abs(served - target) / target
        comparison[f"{name}_vs_reference"] = {"max_rel": float(relative.max()), "mean_rel": float(relative.mean()),
                                              "rel_l2": float(np.linalg.norm((served - target).astype(np.float64)) / np.linalg.norm(target.astype(np.float64))),
                                              "max_rel_after_float16_rounding_of_reference": float((np.abs(served - target.astype(np.float16).astype(np.float32)) / target).max())}
    # How far the reference's own other precisions are from the served result, for context.
    for name, dtype in (("bf16", torch.bfloat16), ("fp32", None)):
        other = run_reference(sampled, dtype)
        target = resized(other["depth"], height, width)
        comparison[f"depth_vs_reference_{name}"] = {"rel_l2": float(np.linalg.norm((depth.astype(np.float32) - target).astype(np.float64)) / np.linalg.norm(target.astype(np.float64))),
                                                    "reference_view": common.reference_view(other["extrinsics"]),
                                                    "extrinsics_max_abs": float(np.abs(np.array(body["cameras"]["extrinsics"]) - common.anchor(other["extrinsics"])).max())}
    entry["strided_raw"] = comparison
    result["clips"][clip] = entry
    print(tag, clip, "default cameras", entry["default"]["cameras_vs_reference"], "video", entry["default"]["depth_video_vs_reference_rendering"])
    print(tag, clip, "raw depth", comparison["depth_vs_reference"], "conf", comparison["conf_vs_reference"], "cameras", comparison["cameras_vs_reference"])
json.dump(result, open(os.path.join(OUT, "comparison.json"), "w"), indent=1)
