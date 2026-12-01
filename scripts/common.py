"""Shared pieces of the evidence scripts: inputs, view sampling, the reference import and metrics."""

from __future__ import annotations

import glob
import importlib
import importlib.machinery
import os
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EVIDENCE = os.path.dirname(HERE)
HF_CACHE = os.environ.get("HF_HUB_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))

CLIPS = {
    "robot": os.path.join(EVIDENCE, "inputs", "robot_unitree.mp4"),
    "park": os.path.join(EVIDENCE, "inputs", "own-park-two-people-dog.mp4"),
}
REPOS = {
    "small": "depth-anything/DA3-SMALL",
    "base": "depth-anything/DA3-BASE",
    "large": "depth-anything/DA3-LARGE",
    "large11": "depth-anything/DA3-LARGE-1.1",
    "giant": "depth-anything/DA3-GIANT",
    "giant11": "depth-anything/DA3-GIANT-1.1",
}
# Frame strides of the view sets: "default" is what the server picks without frame_stride
# (the smallest stride that keeps the clip within 128 views); "parity" is a sparser set.
STRIDES = {"default": {"robot": 2, "park": 1}, "parity": {"robot": 5, "park": 4}, "raw": {"robot": 25, "park": 16}}


def snapshot(repo: str) -> str:
    """The cached snapshot directory of a Hub repository."""
    [path] = glob.glob(f"{HF_CACHE}/models--{repo.replace('/', '--')}/snapshots/*")
    return path


def decode(clip: str) -> list[np.ndarray]:
    """All frames of a clip as RGB uint8 arrays, decoded with PyAV like the pipeline does."""
    import av

    with av.open(CLIPS[clip]) as container:
        return [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]


def import_reference():
    """Import the upstream ``DepthAnything3`` class.

    moviepy, pycolmap, evo, trimesh and plyfile are imported by the upstream export package at
    import time but never called by inference; they are replaced by stub modules when missing.
    """

    class _Stub(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {})

    for name in ["moviepy.editor", "pycolmap", "evo.core.trajectory", "trimesh", "plyfile"]:
        try:
            importlib.import_module(name)
            continue
        except ImportError:
            pass
        parts = name.split(".")
        for i in range(1, len(parts) + 1):
            sub = ".".join(parts[:i])
            if sub not in sys.modules:
                module = _Stub(sub)
                module.__spec__ = importlib.machinery.ModuleSpec(sub, None)
                module.__path__ = []
                sys.modules[sub] = module
    from depth_anything_3.api import DepthAnything3

    return DepthAnything3


def load_port(repo: str, dtype):
    """The vLLM-Omni pipeline with the released weights loaded through its strict ``load_weights``."""
    from types import SimpleNamespace

    from safetensors.torch import load_file

    from vllm_omni.diffusion.models.depth_anything_3 import pipeline_depth_anything_3 as P

    pipe = P.DepthAnything3Pipeline(od_config=SimpleNamespace(model=repo, revision=None, dtype=dtype))
    state = load_file(os.path.join(snapshot(repo), "model.safetensors"))
    loaded = pipe.load_weights(state.items())
    skipped = [name for name in state if name.startswith(P.SKIPPED_WEIGHT_PREFIXES)]
    info = {
        "checkpoint_tensors": len(state),
        "loaded": len(loaded),
        "skipped": len(skipped),
        "served_parameters": sum(p.numel() for p in pipe.parameters()),
    }
    return pipe, info


def anchor(extrinsics: np.ndarray) -> np.ndarray:
    """World-to-camera [N, 3, 4] re-anchored to view 0 (float64), independent of the pipeline's code."""
    e = np.asarray(extrinsics, dtype=np.float64)
    rotation = e[:, :, :3] @ e[0, :, :3].T
    translation = e[:, :, 3] - rotation @ e[0, :, 3]
    return np.concatenate([rotation, translation[:, :, None]], axis=2)


def reference_view(extrinsics: np.ndarray) -> int:
    """The view whose raw extrinsics are closest to the identity, i.e. the reference view the encoder picked."""
    e = np.asarray(extrinsics, dtype=np.float64)
    return int(np.linalg.norm((e - np.eye(3, 4)).reshape(len(e), -1), axis=1).argmin())


def rotation_angle_deg(rotation: np.ndarray) -> np.ndarray:
    """Rotation angles in degrees of [..., 3, 3] matrices."""
    return np.degrees(np.arccos(np.clip((np.trace(rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))


def environment() -> dict:
    """Versions and hardware of the running process."""
    import subprocess

    import torch

    def version(package: str) -> str:
        import importlib.metadata as metadata

        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "not installed"

    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader", "-i", "0"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    return {
        "gpu": gpu,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "vllm": version("vllm"),
        "av": version("av"),
        "opencv": version("opencv-python-headless"),
        "numpy": version("numpy"),
        "python": sys.version.split()[0],
        "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(),
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
    }
