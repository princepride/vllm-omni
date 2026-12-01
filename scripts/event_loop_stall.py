"""How long do request decoding and response rendering stall the server's event loop?

Both run in worker threads (asyncio.to_thread) but hold the GIL. A ticker task on the loop records the longest gap
between two of its 5 ms wake-ups while (1) a `frames` JSON part at different sizes is decoded and validated and
(2) the response for 4096 bodies (the instance cap) is rendered. Instances are the real SAM 3 instances of the park
clip, repeated over frame indices; larger sizes pad the masks' run lists the way wider masks would.
Usage: python event_loop_stall.py <sam3_segmentation_response.json> <out.json>
"""
import asyncio, json, sys, time
import numpy as np
from vllm_omni.diffusion.models.sam3d_body import inputs
from vllm_omni.entrypoints.openai.video.bodies import helpers

seg = json.load(open(sys.argv[1]))
instances = [i for f in seg["frames"] for i in f["instances"]]


def frames_json(num_instances, runs_factor):
    frames, k = [], 0
    for index in range(num_instances // 2):
        pair = []
        for person in range(2):
            src = instances[k % len(instances)]; k += 1
            counts = src["mask"]["counts"]
            if runs_factor > 1:   # split every run into `runs_factor` runs separated by zero-length runs: same mask, more runs
                split = []
                for c in counts:
                    parts = [c // runs_factor] * (runs_factor - 1) + [c - (c // runs_factor) * (runs_factor - 1)]
                    for j, p in enumerate(parts):
                        split.append(p)
                        if j < len(parts) - 1: split.append(0)
                counts = split
            pair.append({"id": person, "score": src["score"], "box": src["box"], "mask": {"size": src["mask"]["size"], "counts": counts}})
        frames.append({"frame_index": index, "instances": pair})
    return json.dumps(frames).encode()


async def stall(function, *args):
    gaps = []
    async def ticker():
        last = time.perf_counter()
        while True:
            await asyncio.sleep(0.005)
            now = time.perf_counter(); gaps.append(now - last); last = now
    task = asyncio.create_task(ticker())
    await asyncio.sleep(0.05)
    start = time.perf_counter()
    result = await asyncio.to_thread(function, *args)
    elapsed = time.perf_counter() - start
    task.cancel()
    return result, elapsed, max(gaps) - 0.005


async def main():
    records = []
    for num, factor in ((4096, 1), (4096, 2), (4096, 4)):
        body = frames_json(num, factor)
        for rep in range(3):
            _, elapsed, gap = await stall(helpers.parse_video_bodies_prompts, body, None, False)
            records.append(dict(step="decode+validate frames", instances=num, json_mib=len(body) / 2**20, kb_per_instance=len(body) / num / 1000, seconds=elapsed, longest_loop_stall_s=gap, repetition=rep))
            print(records[-1], flush=True)
    rng = np.random.default_rng(0)
    for n in (211, 4096):
        payload = dict(width=480, height=832, fps=24.0, num_frames=2048, frames=list(range((n + 1) // 2)),
                       frame_index=(np.arange(n) // 2).astype(np.int32), id=(np.arange(n) % 2).astype(np.int32),
                       box=rng.random((n, 4), dtype=np.float32) * 400, focal_length=np.full(n, 960.5, np.float32),
                       camera_translation=rng.standard_normal((n, 3)).astype(np.float32), keypoints_3d=rng.standard_normal((n, 70, 3)).astype(np.float32),
                       keypoints_2d=rng.standard_normal((n, 70, 2)).astype(np.float32) * 300, global_rotation=rng.standard_normal((n, 3)).astype(np.float32),
                       body_pose=rng.standard_normal((n, 133)).astype(np.float32), hand_pose=rng.standard_normal((n, 108)).astype(np.float32),
                       shape=rng.standard_normal((n, 45)).astype(np.float32), scale=rng.standard_normal((n, 28)).astype(np.float32))
        for rep in range(3):
            body, elapsed, gap = await stall(helpers.render_video_bodies_response, payload, "m")
            records.append(dict(step="render response", bodies=n, response_mib=len(body) / 2**20, seconds=elapsed, longest_loop_stall_s=gap, repetition=rep))
            print(records[-1], flush=True)
    json.dump(records, open(sys.argv[2], "w"), indent=1)

asyncio.run(main())
