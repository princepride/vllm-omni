"""The Hub calls the pipeline and its loader make for a repository id, run against the ungated copy.

A server cannot be started with `jetjodh/sam-3d-body-dinov3`: only the gated `facebook/` ids are recognized as SAM 3D
Body checkpoints (server_hub_id/serve.log). This script runs the three calls that fetch the checkpoint for a Hub id,
outside the server and with an empty cache, to show that they resolve and download a repository of this layout:
  1. vllm.transformers_utils.repo_utils.get_hf_file_bytes("model_config.yaml", repo, None)      (pipeline constructor)
  2. download_weights_from_hf_specific(repo, None, ["assets/mhr_model.pt"], None)               (pipeline constructor)
  3. DiffusersPipelineLoader._prepare_weights(repo, None, None, False, ["model.ckpt"])          (weight loading)
It does not exercise checkpoint recognition, the server or the gated official repository.
Run from the evidence directory:  HF_HUB_CACHE=<empty directory> PYTHONPATH=<worktree> python scripts/hub_download_helpers.py
(without HF_HUB_OFFLINE). Writes provenance/hub_download_helpers.json.
"""
import hashlib, json, os, time

REPO = "jetjodh/sam-3d-body-dinov3"
assert not os.environ.get("HF_HUB_OFFLINE") and not os.listdir(os.environ["HF_HUB_CACHE"]), "needs the network and an empty HF_HUB_CACHE"

from vllm.config import LoadConfig
from vllm.transformers_utils.repo_utils import get_hf_file_bytes
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


out = {"repository": REPO, "commit": os.environ.get("VLLM_OMNI_COMMIT"), "calls": {}}
t = time.perf_counter()
config = get_hf_file_bytes("model_config.yaml", REPO, None)
out["calls"]["get_hf_file_bytes(model_config.yaml)"] = {"seconds": time.perf_counter() - t, "bytes": len(config), "sha256": hashlib.sha256(config).hexdigest()}
t = time.perf_counter()
root = download_weights_from_hf_specific(REPO, None, ["assets/mhr_model.pt"], None)
rig = os.path.join(root, "assets/mhr_model.pt")
out["calls"]["download_weights_from_hf_specific(assets/mhr_model.pt)"] = {"seconds": time.perf_counter() - t, "bytes": os.path.getsize(rig), "sha256": sha256(rig),
                                                                       "snapshot": os.path.basename(root)}
t = time.perf_counter()
loader = DiffusersPipelineLoader(LoadConfig(), OmniDiffusionConfig(model=REPO))
folder, files, use_safetensors = loader._prepare_weights(REPO, None, None, False, ["model.ckpt"])
out["calls"]["DiffusersPipelineLoader._prepare_weights(model.ckpt)"] = {"seconds": time.perf_counter() - t, "files": [os.path.relpath(f, folder) for f in files],
                                                                    "bytes": [os.path.getsize(f) for f in files], "sha256": [sha256(f) for f in files],
                                                                    "use_safetensors": use_safetensors, "snapshot": os.path.basename(str(folder))}
os.makedirs("provenance", exist_ok=True)
json.dump(out, open("provenance/hub_download_helpers.json", "w"), indent=1)
print(json.dumps(out, indent=1))
