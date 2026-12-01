"""Latency and peak GPU memory of one network forward against the number of person crops (BF16 backbone).

Crops are the park clip's person crops with masks, repeated to fill the batch. Per batch size: one warm-up forward,
then REPS timed forwards with torch.cuda.synchronize(); peak allocated memory over the timed forwards.
Run from the evidence directory:  PYTHONPATH=<worktree> python scripts/capacity.py [float32]
Writes capacity/forward_capacity.json, or capacity/forward_capacity_float32.json for the FP32 backbone (--dtype float32).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np, torch
REPS = 5
FP32 = sys.argv[1:] == ["float32"]
pipe = P.build_pipeline(torch.float32 if FP32 else torch.bfloat16)
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import default_intrinsics
frames = P.clip_frames()
prompts, _, _ = P.request("masks_default")
K = default_intrinsics(frames.shape[2], frames.shape[1])
crops = [pipe._crop(frames[index], index, prompt, K, True) for index, people in prompts.items() for prompt in people]
weights_gib = torch.cuda.memory_allocated() / 2**30
out = {"meta": {"commit": os.environ.get("VLLM_OMNI_COMMIT"), "backbone_dtype": str(pipe.model.backbone.dtype), **P.environment()},
       "allocated_after_load_gib": weights_gib, "forward": []}
for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    batch = [crops[i % len(crops)] for i in range(n)]
    pipe._run_network(batch)
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(REPS):
        torch.cuda.synchronize(); t = time.perf_counter(); pipe._run_network(batch); torch.cuda.synchronize(); times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**30
    row = {"crops": n, "seconds": times, "seconds_median": float(np.median(times)), "seconds_min": min(times), "seconds_max": max(times),
           "ms_per_body_median": float(np.median(times) / n * 1000), "peak_allocated_gib": peak, "activations_gib": peak - weights_gib,
           "reserved_gib": torch.cuda.memory_reserved() / 2**30}
    out["forward"].append(row)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "seconds"}, flush=True)
os.makedirs("capacity", exist_ok=True)
json.dump(out, open("capacity/forward_capacity_float32.json" if FP32 else "capacity/forward_capacity.json", "w"), indent=1)
