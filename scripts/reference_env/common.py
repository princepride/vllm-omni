"""Setup of the reference environment (REFERENCE_DIR/common.py): stubs, paths, model loading.

REFERENCE_DIR holds this file, a clone of facebookresearch/sam-3d-body at b5c765a0d89d789985e186d396315e7590887b94
in `sam-3d-body/`, and a venv with torch, yacs and roma. The clone is not edited.

Stubs installed in sys.modules (instead of installing packages or editing the clone):
  pytorch_lightning  - only used as a base class (LightningModule), a logger decorator
                       (rank_zero_only) and a training callback base class.
  torchmetrics       - imported by the DINOv3 torch.hub hubconf (segmentor eval code), unused.
  braceexpand        - imported at module level by sam_3d_body/data/utils/io.py, only used by
                       the webdataset URL helper.
"""
import contextlib
import io
import json
import os
import sys
import time
import types

D = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(D, "sam-3d-body")
# torch.hub clones facebookresearch/dinov3 (code only) here instead of ~/.cache/torch
os.environ.setdefault("TORCH_HOME", os.path.join(D, "torch_home"))
os.environ.setdefault("HF_HUB_CACHE", "/mnt/scratch/hf-hub")
# Upstream mhr_head.py switches from the TorchScript asset to `mhr.mhr.MHR.from_files` whenever that
# import works and this variable is unset. Pin the TorchScript path (the `mhr` package was installed
# into this venv later, only for mhr_equivalence.py).
os.environ.setdefault("MOMENTUM_ENABLED", "0")

import numpy as np
import torch
import torch.nn as nn

SNAPS = {
    "dinov3": "/mnt/scratch/hf-hub/models--jetjodh--sam-3d-body-dinov3/snapshots/1f026b2cc9076fd460243dae553cff9b0dcd199d",
    "vith": "/mnt/scratch/hf-hub/models--jetjodh--sam-3d-body-vith/snapshots/6ae58cfdfc755fd11903840e86decfe74d616292",
}
VARIANT = os.environ.get("SAM3DB_VARIANT", "dinov3")  # dinov3 (default) | vith
SNAP = SNAPS[VARIANT]
# further modules the DINOv3 hubconf import chain needs at import time only
HUB_STUBS = ["termcolor"]


def install_stubs():
    pl = types.ModuleType("pytorch_lightning")

    class LightningModule(nn.Module):
        def save_hyperparameters(self, *a, **k):
            pass

        @property
        def device(self):
            return next(self.parameters()).device

    class _Dummy:
        def __init__(self, *a, **k):
            pass

    pl.LightningModule = LightningModule
    cb = types.ModuleType("pytorch_lightning.callbacks")
    cb.ModelCheckpoint = _Dummy
    pl.callbacks = cb
    lg = types.ModuleType("pytorch_lightning.loggers")
    lg.TensorBoardLogger = _Dummy
    lg.WandbLogger = _Dummy
    pl.loggers = lg
    ut = types.ModuleType("pytorch_lightning.utilities")
    ut.rank_zero_only = lambda f: f
    pl.utilities = ut
    sys.modules.update({
        "pytorch_lightning": pl,
        "pytorch_lightning.callbacks": cb,
        "pytorch_lightning.loggers": lg,
        "pytorch_lightning.utilities": ut,
    })
    be = types.ModuleType("braceexpand")
    be.braceexpand = lambda s: [s]
    sys.modules["braceexpand"] = be
    # facebookresearch/dinov3 hubconf.py imports its segmentation eval code, which imports
    # torchmetrics.Metric at module level; never used for the backbone.
    if "torchmetrics" not in sys.modules:
        tm = types.ModuleType("torchmetrics")

        class Metric(nn.Module):
            pass

        tm.Metric = Metric
        tm.MetricCollection = Metric
        sys.modules["torchmetrics"] = tm
    for name in HUB_STUBS:
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            if name == "termcolor":
                m.colored = lambda s, *a, **k: s
            sys.modules[name] = m
    # ViT-H variant only: sam_3d_body/models/backbones/vit.py imports three helpers from timm.
    try:
        import timm  # noqa: F401
    except ImportError:
        tl = types.ModuleType("timm.models.layers")

        def _drop_path(x, drop_prob=0.0, training=False, scale_by_keep=True):
            if drop_prob == 0.0 or not training:
                return x
            keep = 1 - drop_prob
            mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
            return x * (mask.div_(keep) if scale_by_keep else mask)

        tl.drop_path = _drop_path
        tl.to_2tuple = lambda x: tuple(x) if isinstance(x, (tuple, list)) else (x, x)
        tl.trunc_normal_ = nn.init.trunc_normal_
        tm_ = types.ModuleType("timm")
        tmm = types.ModuleType("timm.models")
        tm_.models = tmm
        tmm.layers = tl
        sys.modules.update({"timm": tm_, "timm.models": tmm, "timm.models.layers": tl})
    if REPO not in sys.path:
        sys.path.insert(0, REPO)


def load_model(device="cuda", strict_report=True):
    """Mirror of sam_3d_body.build_models.load_sam_3d_body but with weights_only=True and a
    key report. Returns model, cfg, info."""
    install_stubs()
    from sam_3d_body.models.meta_arch import SAM3DBody
    from sam_3d_body.utils.config import get_config

    cfg = get_config(os.path.join(SNAP, "model_config.yaml"))
    cfg.defrost()
    cfg.MODEL.MHR_HEAD.MHR_MODEL_PATH = os.path.join(SNAP, "assets", "mhr_model.pt")
    cfg.freeze()
    t0 = time.time()
    model = SAM3DBody(cfg)
    t1 = time.time()
    sd = torch.load(os.path.join(SNAP, "model.ckpt"), map_location="cpu", weights_only=True)
    if "state_dict" in sd:
        sd = sd["state_dict"]
    res = model.load_state_dict(sd, strict=False)
    info = dict(
        build_s=t1 - t0,
        load_s=time.time() - t1,
        n_ckpt_tensors=len(sd),
        missing=list(res.missing_keys),
        unexpected=list(res.unexpected_keys),
    )
    model = model.to(device).eval()
    return model, cfg, info


def build_estimator(model, cfg):
    from sam_3d_body import SAM3DBodyEstimator

    with contextlib.redirect_stdout(io.StringIO()):
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
    return est
