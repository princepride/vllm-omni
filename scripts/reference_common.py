"""Load the unedited reference implementation (facebookresearch/sam-3d-body) the way the probe did.

REFERENCE_DIR must hold the reference environment: `common.py` (scripts/reference_env/common.py: import stubs for pytorch_lightning/braceexpand/torchmetrics,
weights_only loading), the clone `sam-3d-body/` at commit b5c765a0d89d789985e186d396315e7590887b94 and a venv with
`yacs` and `roma`. The checkpoint is the local snapshot of jetjodh/sam-3d-body-dinov3 (revision in common.SNAP).
"""
import json, os, sys
import av
import numpy as np

REFERENCE_DIR = os.environ["REFERENCE_DIR"]
CLIP = "inputs/park-two-people-dog.mp4"
CONFIGS = {  # name: (use masks, intrinsics file or None)
    "boxes_default": (False, None),
    "masks_default": (True, None),
    "masks_intrinsics": (True, "inputs/intrinsics_per_frame.json"),
    "boxes_single_intrinsics": (False, "inputs/intrinsics_single.json"),
}


def load_reference():
    sys.path.insert(0, REFERENCE_DIR)
    import common as C
    model, cfg, info = C.load_model()
    return C, model, cfg, C.build_estimator(model, cfg)


def clip_frames(path=CLIP):
    with av.open(path) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def decode_rle(mask):
    height, width = mask["size"]
    counts = mask["counts"]
    return np.repeat((np.arange(len(counts)) % 2).astype(np.uint8), counts).reshape((height, width), order="F")


def people(frames_json, use_masks):
    """-> {frame_index: (ids, boxes float32 [n, 4], masks uint8 [n, H, W] or None)} for frames with people."""
    out = {}
    for frame in json.load(open(frames_json)):
        inst = frame["instances"]
        if inst:
            out[frame["frame_index"]] = ([i["id"] for i in inst], np.array([i["box"] for i in inst], np.float32),
                                         np.stack([decode_rle(i["mask"]) for i in inst]) if use_masks else None)
    return out


def intrinsics(path, frame_index):
    """The request's intrinsics for a frame as float32 [1, 3, 3], or None for the reference default."""
    if path is None:
        return None
    K = json.load(open(path))
    return np.array(K if isinstance(K[0][0], (int, float)) else K[frame_index], np.float32)[None]
