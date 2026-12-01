"""Record the revisions, checkpoints, hardware and software the evidence was produced with.

Usage: env_omni.sh write_environment.py <measured_commit> <final_commit>
Writes environment.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys

import common
import vllm_omni  # noqa: F401  (vLLM disables PyTorch's cuDNN attention backend at import, as in every measured process)

worktree = os.environ.get("DA3_WORKTREE", os.path.expanduser("~/vo-worktrees/da3"))
reference = os.environ.get("DA3_REFERENCE", os.path.expanduser("~/deploy/experiments/2026-12-01-da3-probe/Depth-Anything-3"))


def git(repo: str, *args: str) -> str:
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=True).stdout.strip()


def sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


checkpoints = {}
for tag, repo in common.REPOS.items():
    path = common.snapshot(repo)
    weights = os.path.join(path, "model.safetensors")
    checkpoints[repo] = {"snapshot_revision": os.path.basename(path), "model_safetensors_sha256": sha256(weights),
                         "model_safetensors_bytes": os.path.getsize(weights), "config_model_name": json.load(open(os.path.join(path, "config.json")))["model_name"]}
inputs = {name: {"file": os.path.relpath(path, common.EVIDENCE), "sha256": sha256(path), "bytes": os.path.getsize(path)} for name, path in common.CLIPS.items()}
measured, final = sys.argv[1], sys.argv[2]
record = {
    "vllm_omni": {"measured_commit": git(worktree, "rev-parse", measured), "final_commit": git(worktree, "rev-parse", final),
                  "base_commit": git(worktree, "merge-base", final, "origin/main"),
                  "files_changed_between_measured_and_final": git(worktree, "diff", "--name-only", measured, final).splitlines()},
    "reference": {"repository": "https://github.com/ByteDance-Seed/Depth-Anything-3", "commit": git(reference, "rev-parse", "HEAD"),
                  "local_modifications": git(reference, "status", "--porcelain")},
    "checkpoints": checkpoints, "inputs": inputs, "environment": common.environment(),
    "os": subprocess.run(["bash", "-c", ". /etc/os-release && echo $PRETTY_NAME"], capture_output=True, text=True).stdout.strip(),
}
json.dump(record, open(os.path.join(common.EVIDENCE, "environment.json"), "w"), indent=1)
print(json.dumps(record, indent=1))
