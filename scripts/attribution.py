"""What each substitution and setting contributes to the difference from the reference (park clip, 211 bodies).

1. Backbone: Transformers DINOv3 (this port) vs the reference's torch.hub DINOv3, same BF16 weights, same crops:
   number of differing feature values, under PyTorch's default attention kernels and under vLLM's process setting.
2. Attention kernel: the network called directly under vLLM's process-wide setting (cuDNN SDPA disabled), i.e.
   without the pipeline's _default_sdpa_kernels(), against the reference outputs.
3. Precision: the pipeline with an FP32 backbone (--dtype float32) against the BF16 reference outputs.
4. For scale: the production pipeline (BF16, default kernels) against the same reference outputs.
Run from the evidence directory with the probe's venv and PYTHONPATH=<worktree>. Writes parity/attribution.json.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np, torch
pipe = P.build_pipeline()                                   # before the reference: its import stubs break `import transformers`
from vllm_omni.diffusion.models.sam3d_body import pipeline_sam3d_body as PL
from vllm_omni.diffusion.models.sam3d_body.backbone import backbone_features
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import default_intrinsics
frames = P.clip_frames()
out = {"meta": {"commit": os.environ.get("VLLM_OMNI_COMMIT"), **P.environment()}}
Kd = default_intrinsics(frames.shape[2], frames.shape[1])


def crops_of(config):
    prompts, K, use_masks = P.request(config)
    return [pipe._crop(frames[i], i, p, Kd if K is None else K[i], use_masks) for i, people in prompts.items() for p in people]


def network_direct(pipeline, crops):
    """The tensors Sam3DBodyPipeline._run_network builds, fed to the network without touching the attention setting."""
    dev = pipeline._device
    t = lambda values: torch.from_numpy(np.stack(values)).to(device=dev, dtype=torch.float32)
    empty = np.zeros((512, 512), np.uint8)
    parts = []
    with torch.inference_mode():
        for i in range(0, len(crops), PL.CHUNK_SIZE):
            c = crops[i:i + PL.CHUNK_SIZE]
            o = pipeline.model(images=t([x.image for x in c]).permute(0, 3, 1, 2).div(255), masks=t([empty if x.mask is None else x.mask for x in c]).unsqueeze(1),
                               mask_scores=t([0.0 if x.mask is None else 1.0 for x in c]), bbox_center=t([x.center for x in c]), bbox_scale=t([x.side for x in c]),
                               affine=t([x.affine for x in c]), cam_int=t([x.cam_int for x in c]), rig=pipeline.rig)
            parts.append({k: o[n].float().cpu().numpy() for k, n in PL.BODY_FIELDS.items()})
    res = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    res["frame_index"] = np.array([x.frame_index for x in crops]); res["id"] = np.array([x.id for x in crops]); res["box"] = np.stack([x.box for x in crops])
    return res


assert not torch.backends.cuda.cudnn_sdp_enabled(), "vLLM is expected to have disabled the cuDNN attention kernel in this process"
for config in ("boxes_default", "masks_default"):
    ref = np.load(f"reference/{config}.npz")
    prompts, K, use_masks = P.request(config)
    crops = crops_of(config)
    out[f"{config}: production pipeline (BF16, default kernels) vs reference"] = P.difference(pipe.estimate(frames, prompts, K, use_masks=use_masks), ref)
    out[f"{config}: network under vLLM's attention setting (BF16) vs reference"] = P.difference(network_direct(pipe, crops), ref)
    print(config, "done", flush=True)

# 1. backbone features, port vs reference backbone, same process
sys.path.insert(0, os.environ["REFERENCE_DIR"])
import reference_common as R
C, ref_model, cfg, est = R.load_reference()
crops = crops_of("boxes_default")
rows = {}
for setting in ("pytorch_default_kernels", "vllm_process_setting"):
    differing = total = 0; max_abs = 0.0
    with torch.no_grad():
        for i in range(0, len(crops), 16):
            x = torch.from_numpy(np.stack([c.image for c in crops[i:i + 16]])).cuda().float().permute(0, 3, 1, 2).div(255)
            x = ((x - pipe.model.image_mean) / pipe.model.image_std).to(torch.bfloat16)
            if setting == "pytorch_default_kernels":
                with PL._default_sdpa_kernels():
                    a, b = backbone_features(pipe.model.backbone, x).float(), ref_model.backbone(x).float()
            else:
                a, b = backbone_features(pipe.model.backbone, x).float(), ref_model.backbone(x).float()
            differing += int((a != b).sum()); total += a.numel(); max_abs = max(max_abs, float((a - b).abs().max()))
    rows[setting] = {"crops": len(crops), "feature_values": total, "differing_values": differing, "max_abs_difference": max_abs}
out["backbone: Transformers DINOv3 vs reference torch.hub DINOv3 (BF16)"] = rows
print(rows, flush=True)
del ref_model, est
torch.cuda.empty_cache()

# 3. FP32 backbone
pipe32 = P.build_pipeline(torch.float32)
for config in ("boxes_default", "masks_default"):
    prompts, K, use_masks = P.request(config)
    out[f"{config}: pipeline with FP32 backbone vs BF16 reference"] = P.difference(pipe32.estimate(frames, prompts, K, use_masks=use_masks), np.load(f"reference/{config}.npz"))
os.makedirs("parity", exist_ok=True)
json.dump(out, open("parity/attribution.json", "w"), indent=1)
for k, v in out.items():
    if isinstance(v, dict) and "keypoints_3d" in v:
        print(k, "| kp3d mm max %.4f mean %.4f | cam_t mm max %.4f | kp2d px max %.4f" % (v["keypoints_3d"]["max"], v["keypoints_3d"]["mean"], v["camera_translation"]["max"], v["keypoints_2d"]["max"]))
