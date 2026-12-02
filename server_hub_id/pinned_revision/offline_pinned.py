"""Omni.generate with the ungated copy pinned to its verified revision; compares with the measured run's server response."""
import json, sys
import numpy as np
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

evidence, out = sys.argv[1], sys.argv[2]
frames = json.load(open(f"{evidence}/inputs/frames.json"))
omni = Omni(model="jetjodh/sam-3d-body-dinov3", revision="1f026b2cc9076fd460243dae553cff9b0dcd199d")
prompt = {"prompt": "", "multi_modal_data": {"video": f"{evidence}/inputs/park-two-people-dog.mp4"}}
outputs = list(omni.generate(prompt, OmniDiffusionSamplingParams(extra_args={"frames": frames})))
payload = outputs[0].multimodal_output["video_bodies"]
served = json.load(open(f"{evidence}/server/masks_default.json"))
kp = np.array([b["keypoints_3d"] for f in served["frames"] for b in f["bodies"]])
result = {"bodies": int(len(payload["id"])), "keypoints_3d_max_abs_diff_m": float(np.abs(payload["keypoints_3d"] - kp).max())}
json.dump(result, open(out, "w"), indent=1)
print(result)
