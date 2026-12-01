"""vLLM-Omni pipeline latency and memory on the same 211 person crops as perf_reference.py (masks, default
intrinsics), BF16 backbone, production defaults.

Scopes, each warm, REPS repetitions over all 211 crops, torch.cuda.synchronize() around every timed call:
  network/batch_1     Sam3DBodyPipeline._run_network on one crop at a time (211 forwards)
  network/per_frame   the reference's batching: the people of one frame per forward (113 forwards of 1 or 2 crops)
  network/chunk_64    the production chunk size (forwards of 64, 64, 64 and 19 crops)
  end_to_end          Sampipeline.estimate on the decoded frames: crops on CPU, chunks of 64, results as numpy
Run from the evidence directory:  PYTHONPATH=<worktree> python scripts/perf_port.py
Writes performance/port.json (raw per-call records).
"""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import port_common as P
import numpy as np, torch
REPS = 5
pipe = P.build_pipeline()
from vllm_omni.diffusion.models.sam3d_body import pipeline_sam3d_body as PL
from vllm_omni.diffusion.models.sam3d_body.sam_licensed.transforms import default_intrinsics
frames = P.clip_frames()
prompts, _, _ = P.request("masks_default")
K = default_intrinsics(frames.shape[2], frames.shape[1])
t0 = time.perf_counter()
by_frame = {index: [pipe._crop(frames[index], index, prompt, K, True) for prompt in people] for index, people in prompts.items() if people}
crop_ms = (time.perf_counter() - t0) / sum(map(len, by_frame.values())) * 1000
crops = [crop for group in by_frame.values() for crop in group]
weights_gib = torch.cuda.memory_allocated() / 2**30
batchings = {"batch_1": [[c] for c in crops], "per_frame": list(by_frame.values()),
             "chunk_64": [crops[i:i + PL.CHUNK_SIZE] for i in range(0, len(crops), PL.CHUNK_SIZE)]}


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize(); t = time.perf_counter(); fn(*args, **kwargs); torch.cuda.synchronize()
    return time.perf_counter() - t


records, summary, memory = {}, {}, {"allocated_after_load": weights_gib}
for name, batches in batchings.items():
    for batch in batches: pipe._run_network(batch)            # warm-up pass
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    rows = [{"repetition": rep, "forward": i, "bodies": len(batch), "seconds": timed(pipe._run_network, batch)} for rep in range(REPS) for i, batch in enumerate(batches)]
    records[f"network/{name}"] = rows
    memory[f"peak_allocated_network/{name}"] = torch.cuda.max_memory_allocated() / 2**30
pipe.estimate(frames, prompts, None, use_masks=True)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
records["end_to_end"] = [{"repetition": rep, "forward": 0, "bodies": len(crops), "seconds": timed(pipe.estimate, frames, prompts, None, use_masks=True)} for rep in range(REPS)]
memory["peak_allocated_end_to_end"] = torch.cuda.max_memory_allocated() / 2**30
memory["reserved_at_end"] = torch.cuda.memory_reserved() / 2**30
for scope, rows in records.items():
    per_rep = [sum(r["seconds"] for r in rows if r["repetition"] == rep) for rep in range(REPS)]
    calls = np.array([r["seconds"] for r in rows])
    summary[scope] = {"bodies": len(crops), "forwards_per_repetition": len(rows) // REPS, "repetitions": REPS,
                      "seconds_all_bodies_median": float(np.median(per_rep)), "seconds_all_bodies_min": float(min(per_rep)), "seconds_all_bodies_max": float(max(per_rep)),
                      "ms_per_body_median": float(np.median(per_rep) / len(crops) * 1000), "ms_per_body_min": float(min(per_rep) / len(crops) * 1000), "ms_per_body_max": float(max(per_rep) / len(crops) * 1000),
                      "ms_per_call_median": float(np.median(calls) * 1000), "ms_per_call_min": float(calls.min() * 1000), "ms_per_call_max": float(calls.max() * 1000)}
summary["memory_gib"] = memory
summary["cpu_crop_ms_per_body_first_pass"] = crop_ms
meta = {"implementation": "vLLM-Omni Sam3DBodyPipeline", "commit": os.environ.get("VLLM_OMNI_COMMIT"), "backbone_dtype": str(pipe.model.backbone.dtype), **P.environment()}
os.makedirs("performance", exist_ok=True)
json.dump({"meta": meta, "summary": summary, "records": records}, open("performance/port.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
