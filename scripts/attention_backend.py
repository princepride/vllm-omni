"""The unmodified reference alone: does PyTorch's cuDNN scaled-dot-product-attention backend change its outputs?

PyTorch enables that backend by default; vLLM disables it process-wide when it is imported, so the
served port and every parity run of this bundle (which import vllm_omni next to the reference) run
without it. This script does not import vllm_omni. For each model, clip, view set and precision it
runs the reference with the backend enabled and disabled on identical inputs and records whether the
outputs are identical, the reference view each run picks, and how far depth and fx move.
Usage: env_ref.sh attention_backend.py <tag> [<tag> ...]   (writes parity/attention_backend_504.json)
"""

import json
import os
import sys

import torch

import common

DepthAnything3 = common.import_reference()
assert "vllm" not in sys.modules and "vllm_omni" not in sys.modules
PRECISIONS = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}
VIEW_SETS = (("robot", 25), ("robot", 5), ("robot", 2), ("park", 16), ("park", 4), ("park", 1))


def run(model, inputs, dtype):
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
        out = model(inputs)
    return {key: out[key][0].float() for key in ("depth", "depth_conf", "extrinsics", "intrinsics")}


result = {"pytorch_default_cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(), "torch": torch.__version__, "runs": {}}
for tag in sys.argv[1:]:
    reference = DepthAnything3.from_pretrained(common.REPOS[tag]).to("cuda").eval()
    for clip, stride in VIEW_SETS:
        frames = common.decode(clip)[::stride]
        inputs, _, _ = reference.input_processor(frames, None, None, 504, "upper_bound_resize")
        inputs = inputs.to("cuda")[None].float()
        for name, dtype in PRECISIONS.items():
            torch.backends.cuda.enable_cudnn_sdp(True)
            enabled = run(reference.model, inputs, dtype)
            torch.backends.cuda.enable_cudnn_sdp(False)
            disabled = run(reference.model, inputs, dtype)
            torch.backends.cuda.enable_cudnn_sdp(True)
            depth_on, depth_off = enabled["depth"].double(), disabled["depth"].double()
            fx_on, fx_off = enabled["intrinsics"][:, 0, 0], disabled["intrinsics"][:, 0, 0]
            entry = {"repo": common.REPOS[tag], "clip": clip, "frame_stride": stride, "views": len(frames), "precision": name,
                     "identical": all(torch.equal(enabled[key], disabled[key]) for key in enabled),
                     "reference_view_backend_enabled": common.reference_view(enabled["extrinsics"].cpu().numpy()),
                     "reference_view_backend_disabled": common.reference_view(disabled["extrinsics"].cpu().numpy()),
                     "depth_rel_l2": ((depth_on - depth_off).norm() / depth_off.norm()).item(),
                     "fx_max_rel": ((fx_on - fx_off).abs() / fx_off).max().item()}
            result["runs"][f"{tag}/{clip}/stride{stride}/{name}"] = entry
            print(tag, clip, stride, name, json.dumps({k: entry[k] for k in ("views", "identical", "reference_view_backend_enabled", "reference_view_backend_disabled", "depth_rel_l2", "fx_max_rel")}), flush=True)
    del reference
    torch.cuda.empty_cache()
json.dump(result, open(os.path.join(common.EVIDENCE, "parity", "attention_backend_504.json"), "w"), indent=1)
