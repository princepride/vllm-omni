"""Where the time of a request goes: the pipeline's stages and the response encoding, in one process.

For each clip, the default request (every sampled view, depth video and cameras) with and without
raw depth: decoding and preprocessing, the network forward, upsampling to the returned size, and
on the API side the H.264 depth video, the NPZ archive and the JSON body. One warm-up, then the
median of five runs. HTTP upload and transfer are not included (see server/<model>/requests.json
for end-to-end times).
Usage: env_omni.sh stage_split.py <tag>   (writes perf/stage_split_<tag>.json)
"""

import json
import os
import statistics
import sys
import time

import torch

import common
from vllm_omni.entrypoints.openai.video.depth.helpers import build_video_depth_response, encode_depth_npz, encode_depth_video

tag = sys.argv[1]
pipe, _ = common.load_port(common.REPOS[tag], torch.float16)
pipe = pipe.to("cuda").eval()
REPETITIONS = 5


def timed(function):
    torch.cuda.synchronize()
    start = time.perf_counter()
    value = function()
    torch.cuda.synchronize()
    return value, time.perf_counter() - start


def run(clip: str, raw: bool) -> dict:
    stages = {"forward": 0.0, "upsample": 0.0}
    infer, upsampled = pipe._infer, pipe._upsampled

    def timed_infer(views):
        value, seconds = timed(lambda: infer(views))
        stages["forward"] += seconds
        return value

    def timed_upsampled(maps, height, width):
        value, seconds = timed(lambda: upsampled(maps, height, width))
        stages["upsample"] += seconds
        return value

    pipe._infer, pipe._upsampled = timed_infer, timed_upsampled
    try:
        payload, total = timed(lambda: pipe.estimate(common.CLIPS[clip], return_confidence=raw))
    finally:
        pipe._infer, pipe._upsampled = infer, upsampled
    stages["decode_and_preprocess"] = total - stages["forward"] - stages["upsample"]
    _, stages["encode_depth_video"] = timed(lambda: encode_depth_video(payload["depth"], payload["fps"], "grayscale"))
    if raw:
        _, stages["encode_npz"] = timed(lambda: encode_depth_npz(payload["depth"], payload.get("conf")))
    body, seconds = timed(lambda: build_video_depth_response(payload, "model", "grayscale", raw).model_dump_json())
    stages["base64_and_json"] = seconds - stages["encode_depth_video"] - stages.get("encode_npz", 0.0)
    stages["sum"] = sum(stages.values())
    stages["views"], stages["response_bytes"] = payload["num_frames"], len(body)
    return stages


records = []
for clip in common.CLIPS:
    for raw in (False, True):
        run(clip, raw)
        runs = [run(clip, raw) for _ in range(REPETITIONS)]
        record = {"clip": clip, "return_depth": raw, "repetitions": REPETITIONS,
                  "median_seconds": {key: statistics.median(r[key] for r in runs) for key in runs[0] if key not in ("views", "response_bytes")},
                  "views": runs[0]["views"], "response_bytes": runs[0]["response_bytes"], "runs": runs}
        records.append(record)
        print(clip, "raw" if raw else "default", {key: round(value, 3) for key, value in record["median_seconds"].items()}, flush=True)
json.dump({"repo": common.REPOS[tag], "precision": "FP16 autocast", "environment": common.environment(), "records": records},
          open(os.path.join(common.EVIDENCE, "perf", f"stage_split_{tag}.json"), "w"), indent=1)
