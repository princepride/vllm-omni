"""The offline path: Omni.generate with the video (a path, an array, a list of frames) and the request in extra_args,
compared with the reference.

Run from the evidence directory:  PYTHONPATH=<worktree> python scripts/offline_generate.py
Writes offline/<form>.npz (the returned payloads themselves; with meshes for the file path; `fps` is left out where
it is None) and server/offline_generate.json (summary, the payload's layout and its difference from the reference).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np

if __name__ == "__main__":
    from vllm_omni import Omni
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams
    frames = json.load(open("inputs/frames.json"))
    omni = Omni(model=P.SNAPSHOT)
    try:
        t = time.perf_counter()
        output = omni.generate(
            {"prompt": "", "multi_modal_data": {"video": os.path.abspath(P.CLIP)}},
            OmniDiffusionSamplingParams(extra_args={"frames": frames, "use_masks": True, "return_vertices": True}),
            use_tqdm=False,
        )[0]
        seconds = time.perf_counter() - t
        payload = output.multimodal_output["video_bodies"]
        os.makedirs("offline", exist_ok=True)
        np.savez_compressed("offline/video_as_file_path.npz", **payload)
        layout = {k: ([list(v.shape), str(v.dtype)] if isinstance(v, np.ndarray) else (f"list[{len(v)}]" if isinstance(v, list) else v)) for k, v in payload.items()}
        clip = P.clip_frames()
        other_inputs = {}
        for label, name, video in (("uint8 array [T, H, W, 3]", "video_as_array", clip), ("list of uint8 arrays [H, W, 3]", "video_as_list_of_frames", list(clip))):
            t = time.perf_counter()
            again = omni.generate({"prompt": "", "multi_modal_data": {"video": video}},
                                  OmniDiffusionSamplingParams(extra_args={"frames": frames, "use_masks": True}), use_tqdm=False)[0].multimodal_output["video_bodies"]
            np.savez_compressed(f"offline/{name}.npz", **{k: v for k, v in again.items() if v is not None})
            other_inputs[label] = {"payload": f"offline/{name}.npz", "seconds": time.perf_counter() - t, "fps": again["fps"], "num_frames": again["num_frames"],
                                   "keypoints_3d_max_abs_mm_vs_file_path_call": float(np.abs(again["keypoints_3d"] - payload["keypoints_3d"]).max() * 1000)}
        result = {"commit": os.environ.get("VLLM_OMNI_COMMIT"), "call": "Omni(model=<snapshot>).generate({'prompt': '', 'multi_modal_data': {'video': <path>}}, OmniDiffusionSamplingParams(extra_args={'frames': ..., 'use_masks': True, 'return_vertices': True}))",
                  "seconds_first_call": seconds, "payload": "offline/video_as_file_path.npz", "payload_layout": layout, "vs_reference_masks_default": P.difference(payload, np.load("reference/masks_default.npz")), "other_video_inputs": other_inputs}
        json.dump(result, open("server/offline_generate.json", "w"), indent=1)
        print(json.dumps(result, indent=1)[:2500])
    finally:
        omni.close()
