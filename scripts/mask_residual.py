"""Why do bodies reconstructed with masks differ more between batch sizes than bodies without masks?

The mask prompt goes through PromptEncoder.mask_downscaling: four stride-2 convolutions with LayerNorm2d and GELU and
a 1x1 convolution, all FP32. For the park clip's 211 mask crops this script compares, per crop, the output of every
layer of that stack when the crops are run one at a time and in batches of 8, 19, 60, 64 and 128, and repeats the
comparison with cuDNN disabled (PyTorch's native convolution) for the batch sizes that differ.
Run from the evidence directory:  PYTHONPATH=<worktree> python scripts/mask_residual.py
Writes parity/mask_residual.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np, torch
pipe = P.build_pipeline()
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import default_intrinsics
frames = P.clip_frames()
prompts, _, _ = P.request("masks_default")
K = default_intrinsics(frames.shape[2], frames.shape[1])
crops = [pipe._crop(frames[i], i, p, K, True) for i, people in prompts.items() for p in people]
masks = torch.from_numpy(np.stack([c.mask for c in crops])).cuda().float().unsqueeze(1)
stack = pipe.model.prompt_encoder.mask_downscaling
names = [f"{i}:{type(m).__name__}" for i, m in enumerate(stack)]


@torch.inference_mode()
def layer_outputs(batch_size):
    outs = [[] for _ in stack]
    for i in range(0, len(masks), batch_size):
        x = masks[i:i + batch_size]
        for j, layer in enumerate(stack):
            x = layer(x)
            outs[j].append(x)
    return [torch.cat(o) for o in outs]


def compare(batch_size, single):
    out = layer_outputs(batch_size)
    return {name: {"max_abs": float((a - b).abs().max()), "differing_values": int((a != b).sum()), "values": a.numel(), "reference_abs_max": float(b.abs().max())}
            for name, a, b in zip(names, out, single)}


R = {"meta": {"commit": os.environ.get("VLLM_OMNI_COMMIT"), **P.environment()}, "layers": names, "cudnn_enabled": {}, "cudnn_disabled": {}}
single = layer_outputs(1)
for n in (8, 19, 60, 64, 128):
    R["cudnn_enabled"][f"batch {n} vs 1"] = compare(n, single)
    first = next((k for k, v in R["cudnn_enabled"][f"batch {n} vs 1"].items() if v["differing_values"]), None)
    print("cudnn on : batch", n, "first differing layer:", first, "| final max abs", R["cudnn_enabled"][f"batch {n} vs 1"][names[-1]]["max_abs"], flush=True)
torch.backends.cudnn.enabled = False
single_native = layer_outputs(1)
for n in (8, 19, 60, 64, 128):
    R["cudnn_disabled"][f"batch {n} vs 1"] = compare(n, single_native)
    first = next((k for k, v in R["cudnn_disabled"][f"batch {n} vs 1"].items() if v["differing_values"]), None)
    print("cudnn off: batch", n, "first differing layer:", first, "| final max abs", R["cudnn_disabled"][f"batch {n} vs 1"][names[-1]]["max_abs"], flush=True)
R["cudnn single vs native single, final layer max abs"] = float((single[-1] - single_native[-1]).abs().max())
torch.backends.cudnn.enabled = True
json.dump(R, open("parity/mask_residual.json", "w"), indent=1)
