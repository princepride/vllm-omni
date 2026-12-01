"""Build the vLLM-Omni pipeline in-process (outside the server) from the local checkpoint snapshot.

SNAPSHOT is the local snapshot of jetjodh/sam-3d-body-dinov3 (an ungated copy of facebook/sam-3d-body-dinov3).
The pipeline is constructed with its real constructor and loaded through its own load_weights; nothing is patched.
"""
import json, os
import av
import numpy as np
import torch

SNAPSHOT = os.environ.get("SAM3D_BODY_SNAPSHOT", "/mnt/scratch/hf-hub/models--jetjodh--sam-3d-body-dinov3/snapshots/1f026b2cc9076fd460243dae553cff9b0dcd199d")
CLIP = "inputs/park-two-people-dog.mp4"
CONFIGS = {
    "boxes_default": (False, None),
    "masks_default": (True, None),
    "masks_intrinsics": (True, "inputs/intrinsics_per_frame.json"),
    "boxes_single_intrinsics": (False, "inputs/intrinsics_single.json"),
}
FIELDS = dict(keypoints_3d=("pred_keypoints_3d", 1000, "mm"), keypoints_2d=("pred_keypoints_2d", 1, "px"), camera_translation=("pred_cam_t", 1000, "mm"),
              global_rotation=("global_rot", 1, "rad"), body_pose=("body_pose_params", 1, ""), hand_pose=("hand_pose_params", 1, ""),
              shape=("shape_params", 1, ""), scale=("scale_params", 1, ""), focal_length=("focal_length", 1, "px"), box=("bbox", 1, "px"))


def build_pipeline(dtype=torch.bfloat16, device="cuda"):
    from vllm_omni.diffusion.data import OmniDiffusionConfig
    from vllm_omni.diffusion.models.sam3d_body.pipeline_sam3d_body import Sam3DBodyPipeline
    with torch.device(device):
        pipe = Sam3DBodyPipeline(od_config=OmniDiffusionConfig(model=SNAPSHOT, dtype=dtype))
    state = torch.load(os.path.join(SNAPSHOT, "model.ckpt"), map_location="cpu", weights_only=True)
    pipe.load_weights((("model." + k, v) for k, v in state.items()))
    return pipe.eval()


def clip_frames(path=CLIP):
    with av.open(path) as container:
        return np.stack([frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)])


def request(config):
    """-> (prompts, intrinsics, use_masks) parsed the way the server parses them."""
    from vllm_omni.diffusion.models.sam3d_body import inputs
    use_masks, K = CONFIGS[config]
    prompts = inputs.parse_frames(json.load(open("inputs/frames.json")))
    return prompts, inputs.parse_intrinsics(None if K is None else json.load(open(K)), list(prompts)), use_masks


def difference(mine, reference):
    """max/mean abs difference per field between pipeline-style arrays and a reference npz (same row order)."""
    assert (np.asarray(mine["frame_index"]) == reference["frame_index"]).all() and (np.asarray(mine["id"]) == reference["id"]).all()
    out = {"bodies": int(len(reference["id"]))}
    for key, (ref_key, factor, unit) in FIELDS.items():
        d = np.abs(np.asarray(mine[key], np.float64) - reference[ref_key].astype(np.float64)) * factor
        out[key] = {"max": float(d.max()), "mean": float(d.mean()), "unit": unit}
    return out


def environment():
    import subprocess, transformers, vllm
    smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0")], capture_output=True, text=True).stdout.strip()
    return {"torch": torch.__version__, "cuda": torch.version.cuda, "transformers": transformers.__version__, "vllm": vllm.__version__, "gpu": smi,
            "checkpoint_snapshot": SNAPSHOT, "cudnn_sdp_enabled_in_process": torch.backends.cuda.cudnn_sdp_enabled()}
