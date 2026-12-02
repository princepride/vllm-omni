"""Send the evidence requests to a running `vllm serve <repo> --omni` and save responses and timings.

For both clips: the default request (depth video and cameras), a `return_depth=true` request at a
stride that keeps the response under 50 MB, and the default request with `return_depth=true`
(timed, not saved). Every timed request is repeated after one warm-up request of the same kind.
GPU 0's memory.used is polled with nvidia-smi during the run. The depth videos are also written
as playable MP4 files and probed.

Usage: env_omni.sh server_requests.py <tag> <port>
Writes server/<tag>/{<clip>_default.json, <clip>_stride<k>_raw.json, *_depth.mp4, requests.json}.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time

import av
import pybase64 as base64
import requests

import common

tag, port = sys.argv[1], int(sys.argv[2])
URL = f"http://127.0.0.1:{port}/v1/videos/depth"
OUT = os.path.join(common.EVIDENCE, "server", tag)
os.makedirs(OUT, exist_ok=True)
REPETITIONS = 5
memory_samples: list[int] = []
stop = threading.Event()


def poll_memory() -> None:
    while not stop.is_set():
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", os.environ.get("DA3_GPU", "0")], capture_output=True, text=True)
        if out.stdout.strip().isdigit():
            memory_samples.append(int(out.stdout.strip()))
        time.sleep(0.2)


def post(clip: str | None, data: dict, upload: tuple | None = None) -> tuple[requests.Response, float]:
    start = time.perf_counter()
    if upload is None:
        with open(common.CLIPS[clip], "rb") as f:
            response = requests.post(URL, files={"video": (os.path.basename(common.CLIPS[clip]), f, "video/mp4")}, data=data)
    else:
        response = requests.post(URL, files={"video": upload}, data=data)
    return response, time.perf_counter() - start


def timed(clip: str, data: dict, repetitions: int, save: str | None) -> dict:
    """One warm-up request, then `repetitions` timed ones; the first timed body is saved."""
    warm, warm_seconds = post(clip, data)
    assert warm.status_code == 200, warm.text[:300]
    seconds, sizes = [], []
    for index in range(repetitions):
        response, elapsed = post(clip, data)
        assert response.status_code == 200, response.text[:300]
        seconds.append(elapsed)
        sizes.append(len(response.content))
        if index == 0 and save is not None:
            with open(os.path.join(OUT, save), "wb") as f:
                f.write(response.content)
    return {"clip": clip, "form": data, "warmup_seconds": warm_seconds, "seconds": seconds, "seconds_median": sorted(seconds)[len(seconds) // 2],
            "seconds_min": min(seconds), "seconds_max": max(seconds), "response_bytes": sizes[0], "saved_as": save}


def write_mp4(body_file: str) -> dict:
    """Extract the depth video of a saved response and probe it."""
    body = json.load(open(os.path.join(OUT, body_file)))
    name = body_file.replace(".json", "_depth.mp4")
    data = base64.b64decode(body["video"])
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(data)
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        decoded = sum(1 for _ in container.decode(stream))
        info = {"file": name, "bytes": len(data), "codec": stream.codec_context.name, "pix_fmt": stream.codec_context.pix_fmt,
                "width": stream.codec_context.width, "height": stream.codec_context.height, "frames_in_header": stream.frames,
                "frames_decoded": decoded, "fps": float(stream.average_rate), "duration_seconds": float(stream.duration * stream.time_base)}
    info["response_fields"] = {k: body[k] for k in ("model", "width", "height", "num_frames", "fps", "metric", "inverse", "depth_min", "depth_max")}
    return info


threading.Thread(target=poll_memory, daemon=True).start()
record = {"repo": common.REPOS[os.environ.get("DA3_REPO_TAG", tag)], "url": URL, "repetitions": REPETITIONS, "requests": [], "media": [], "errors": []}
first, first_seconds = post("robot", {"frame_stride": str(common.STRIDES["raw"]["robot"])})
record["first_request_after_startup_seconds"] = first_seconds
assert first.status_code == 200, first.text[:300]
for clip in common.CLIPS:
    stride = common.STRIDES["raw"][clip]
    record["requests"].append({"kind": "default", **timed(clip, {}, REPETITIONS, f"{clip}_default.json")})
    record["requests"].append({"kind": "strided_raw", **timed(clip, {"frame_stride": str(stride), "return_depth": "true"}, REPETITIONS, f"{clip}_stride{stride}_raw.json")})
    record["requests"].append({"kind": "default_raw_not_saved", **timed(clip, {"return_depth": "true"}, 3, None)})
    record["media"].append(write_mp4(f"{clip}_default.json"))
    record["media"].append(write_mp4(f"{clip}_stride{stride}_raw.json"))
for name, clip, data, upload in (
    ("frame_stride=0", "robot", {"frame_stride": "0"}, None),
    ("input_size=500", "robot", {"input_size": "500"}, None),
    ("input_size=1008 with frame_stride=1 (175 frames, limit 32 views)", "robot", {"input_size": "1008", "frame_stride": "1"}, None),
    ("max_res=1 (below the minimum of 2)", "robot", {"max_res": "1"}, None),
    ("upload that is not a video", None, {}, ("clip.mp4", b"this is not a video", "video/mp4")),
):
    response, _ = post(clip, data, upload)
    record["errors"].append({"case": name, "status": response.status_code, "body": response.text[:400]})
degenerate, _ = post("robot", {"max_res": "2", "frame_stride": "25"})
record["degenerate_max_res_2"] = {"status": degenerate.status_code, "width": degenerate.json().get("width"), "height": degenerate.json().get("height")}
stop.set()
record["gpu0_memory_used_mib_peak"] = max(memory_samples)
record["gpu0_memory_used_mib_samples"] = len(memory_samples)
json.dump(record, open(os.path.join(OUT, "requests.json"), "w"), indent=1)
for request in record["requests"]:
    print(tag, request["kind"], request["clip"], "median %.2f s (min %.2f, max %.2f), %d bytes" % (request["seconds_median"], request["seconds_min"], request["seconds_max"], request["response_bytes"]))
print("first request", round(first_seconds, 1), "s; peak GPU 0 memory.used", record["gpu0_memory_used_mib_peak"], "MiB; errors", [(e["case"], e["status"]) for e in record["errors"]], record["degenerate_max_res_2"])
