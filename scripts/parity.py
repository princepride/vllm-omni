"""Parity of the vLLM-Omni Depth Anything 3 port against the upstream reference, in one process.

For every repository and clip: identical preprocessed tensors go through both networks in FP32
and under BF16 and FP16 autocast; the maximum and mean absolute and relative differences of depth,
confidence, extrinsics and intrinsics are recorded, together with the drift between precisions,
which reference view each run picked, and the focal lengths of the camera decoder and of the
reference's ray head.

Usage: env_ref.sh parity.py <tag> [<tag> ...]      tags: small base large large11 giant giant11
Environment: RES (input_size, default 504), TF32=0 (disable TF32 convolutions and matmuls).
Writes parity/parity_<RES>[_notf32]_<tag>.json.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

import common

DepthAnything3 = common.import_reference()
import vllm_omni  # noqa: E402
from vllm_omni.diffusion.models.depth_anything_3 import da3_model as M  # noqa: E402
from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P  # noqa: E402

RES = int(os.environ.get("RES", "504"))
SUFFIX = ""
if os.environ.get("TF32") == "0":
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    SUFFIX = "_notf32"
torch.backends.cudnn.benchmark = False
KEYS = ("depth", "conf", "extrinsics", "intrinsics")
PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}


def difference(a: torch.Tensor, b: torch.Tensor) -> dict:
    a, b = a.double(), b.double()
    d = (a - b).abs()
    rel = d / b.abs().clamp_min(1e-12)
    return {"max_abs": d.max().item(), "mean_abs": d.mean().item(), "max_rel": rel.max().item(), "mean_rel": rel.mean().item()}


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def anchored(e: torch.Tensor) -> torch.Tensor:
    return torch.from_numpy(common.anchor(e.cpu().numpy()))


def named(out) -> dict:
    return {"depth": out["depth"][0].float(), "conf": (out["depth_conf"] if "depth_conf" in out else out["conf"])[0].float(),
            "extrinsics": out["extrinsics"][0].float(), "intrinsics": out["intrinsics"][0].float()}


def run(model, x, dtype) -> dict:
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        return named(model(x))


def compare(port: dict, ref: dict) -> dict:
    out = {key: difference(port[key], ref[key]) for key in KEYS}
    out["bit_identical"] = all(torch.equal(port[key], ref[key]) for key in KEYS)
    out["reference_view"] = {"port": common.reference_view(port["extrinsics"].cpu().numpy()),
                             "reference": common.reference_view(ref["extrinsics"].cpu().numpy())}
    return out


def drift(a: dict, b: dict) -> dict:
    """a against baseline b; cameras compared after re-anchoring to view 0."""
    return {"depth_rel_l2": rel_l2(a["depth"], b["depth"]), "depth": difference(a["depth"], b["depth"]),
            "conf_rel_l2": rel_l2(a["conf"], b["conf"]),
            "extrinsics_anchored_max_abs": difference(anchored(a["extrinsics"]), anchored(b["extrinsics"]))["max_abs"],
            "intrinsics_max_rel": difference(a["intrinsics"], b["intrinsics"])["max_rel"],
            "fx_max_rel": difference(a["intrinsics"][:, 0, 0], b["intrinsics"][:, 0, 0])["max_rel"],
            "reference_view": [common.reference_view(a["extrinsics"].cpu().numpy()), common.reference_view(b["extrinsics"].cpu().numpy())]}


def focal(intrinsics: torch.Tensor) -> dict:
    fx, fy = intrinsics[:, 0, 0].double(), intrinsics[:, 1, 1].double()
    return {"fx_mean": fx.mean().item(), "fy_mean": fy.mean().item(), "fy_over_fx_min": (fy / fx).min().item(),
            "fy_over_fx_mean": (fy / fx).mean().item(), "fy_over_fx_max": (fy / fx).max().item()}


for tag in sys.argv[1:]:
    repo = common.REPOS[tag]
    reference = DepthAnything3.from_pretrained(repo).to("cuda").eval()
    pipe, load_info = common.load_port(repo, torch.float16)
    pipe = pipe.to("cuda").eval()
    result = {"repo": repo, "snapshot": os.path.basename(common.snapshot(repo)), "input_size": RES, "load": load_info,
              "reference_parameters": sum(p.numel() for p in reference.parameters()),
              "vllm_omni_file": vllm_omni.__file__, "environment": common.environment(), "clips": {}}
    for clip in common.CLIPS:
        stride = common.STRIDES["parity"][clip]
        frames = common.decode(clip)[::stride]
        reference_inputs, _, _ = reference.input_processor(frames, None, None, RES, "upper_bound_resize")
        sizes = P.network_sizes(*frames[0].shape[:2], RES)
        port_inputs = torch.stack([P.preprocess(frame, sizes) for frame in frames])
        entry = {"frame_stride": stride, "views": len(frames), "source_hw": list(frames[0].shape[:2]), "resize_steps": [list(s) for s in sizes],
                 "preprocessing_identical": bool(reference_inputs.dtype == port_inputs.dtype and reference_inputs.shape == port_inputs.shape
                                                 and reference_inputs.numpy().tobytes() == port_inputs.numpy().tobytes())}
        x = reference_inputs.to("cuda")[None].float()
        ref_out = {name: run(reference.model, x, dtype) for name, dtype in PRECISIONS.items()}
        port_out = {name: run(pipe.model, x, dtype) for name, dtype in PRECISIONS.items()}
        with torch.inference_mode():
            api_default = named(reference.forward(x, export_feat_layers=[]))
        entry["port_vs_reference"] = {name: compare(port_out[name], ref_out[name]) for name in PRECISIONS}
        entry["reference_api_default_equals_reference_bf16"] = all(torch.equal(api_default[key], ref_out["bf16"][key]) for key in KEYS)
        repeat = run(pipe.model, x, torch.float16)
        entry["port_fp16_repeat_identical"] = all(torch.equal(repeat[key], port_out["fp16"][key]) for key in KEYS)
        entry["nonfinite_values_port_fp16"] = int(sum((~torch.isfinite(v)).sum() for v in port_out["fp16"].values()))
        entry["drift_vs_fp32_free_reference_view"] = {"reference_bf16": drift(ref_out["bf16"], ref_out["fp32"]),
                                                      "port_fp16": drift(port_out["fp16"], ref_out["fp32"])}
        # Arithmetic-only drift: force the reference view FP32 picked, so rounding cannot change it.
        fixed = common.reference_view(port_out["fp32"]["extrinsics"].cpu().numpy())
        original = M.select_reference_view
        M.select_reference_view = lambda tokens: torch.full((tokens.shape[0],), fixed, dtype=torch.long, device=tokens.device)
        try:
            forced = {name: run(pipe.model, x, dtype) for name, dtype in PRECISIONS.items()}
        finally:
            M.select_reference_view = original
        entry["forced_fp32_equals_free_fp32"] = all(torch.equal(forced["fp32"][key], port_out["fp32"][key]) for key in KEYS)
        entry["drift_vs_fp32_fixed_reference_view"] = {"port_bf16": drift(forced["bf16"], port_out["fp32"]),
                                                       "port_fp16": drift(forced["fp16"], port_out["fp32"])}
        entry["focal_camera_decoder"] = {name: focal(port_out[name]["intrinsics"]) for name in PRECISIONS}
        # The reference's ray-based pose head, which the port does not build.
        torch.manual_seed(0)
        with torch.inference_mode(), torch.autocast("cuda", enabled=False):
            ray = reference.model(x, use_ray_pose=True)
        entry["focal_reference_ray_head_fp32"] = focal(ray["intrinsics"][0].float())
        result["clips"][clip] = entry
        if RES > 504:
            # A default request cannot hold that many views above input_size 504.
            print(tag, clip, {name: entry["port_vs_reference"][name]["bit_identical"] for name in PRECISIONS}, flush=True)
            continue
        # The larger view set a default server request samples: port against reference only.
        stride = common.STRIDES["default"][clip]
        frames = common.decode(clip)[::stride]
        reference_inputs, _, _ = reference.input_processor(frames, None, None, RES, "upper_bound_resize")
        port_inputs = torch.stack([P.preprocess(frame, sizes) for frame in frames])
        x = reference_inputs.to("cuda")[None].float()
        entry["default_view_set"] = {
            "frame_stride": stride, "views": len(frames),
            "preprocessing_identical": bool(reference_inputs.numpy().tobytes() == port_inputs.numpy().tobytes()),
            "port_vs_reference": {name: compare(run(pipe.model, x, dtype), run(reference.model, x, dtype)) for name, dtype in PRECISIONS.items()},
        }
        result["clips"][clip] = entry
        print(tag, clip, {name: entry["port_vs_reference"][name]["bit_identical"] for name in PRECISIONS},
              "default view set", {name: entry["default_view_set"]["port_vs_reference"][name]["bit_identical"] for name in PRECISIONS},
              "preprocessing_identical", entry["preprocessing_identical"], entry["default_view_set"]["preprocessing_identical"], flush=True)
    path = os.path.join(common.EVIDENCE, "parity", f"parity_{RES}{SUFFIX}_{tag}.json")
    json.dump(result, open(path, "w"), indent=1)
    del reference, pipe
    torch.cuda.empty_cache()
