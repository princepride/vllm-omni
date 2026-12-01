"""Reference latency and memory on the park clip's 211 person crops (masks, default intrinsics), BF16 backbone.

Reference batching: one call per frame with the people of that frame (1 or 2). Two scopes are timed, each warm,
REPS repetitions over all 113 frames with people, torch.cuda.synchronize() around every timed call:
  end_to_end  SAM3DBodyEstimator.process_one_image (its CPU crop, torch.cuda.empty_cache, network, .cpu())
  network     SAM3DBody.forward_step(batch, "body") on batches prepared beforehand
Run from the evidence directory with the probe's venv. Writes performance/reference.json (raw per-call records).
"""
import contextlib, io, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import reference_common as R
import numpy as np, torch
REPS = 5
C, model, cfg, est = R.load_reference()
frames = R.clip_frames()
people = R.people("inputs/frames.json", True)
from sam_3d_body.data.utils.prepare_batch import prepare_batch
from sam_3d_body.utils import recursive_to
weights_gib = torch.cuda.memory_allocated() / 2**30


def end_to_end(index):
    ids, boxes, masks = people[index]
    with contextlib.redirect_stdout(io.StringIO()):
        return est.process_one_image(frames[index], bboxes=boxes, masks=masks, cam_int=None, inference_type="body")


def prepared(index):
    ids, boxes, masks = people[index]
    m = masks.reshape(-1, *frames[index].shape[:2], 1).astype(np.uint8)
    batch = recursive_to(prepare_batch(frames[index], est.transform, boxes, m, np.ones(len(m), np.float32)), "cuda")
    return batch


def timed(fn, *args):
    torch.cuda.synchronize(); t = time.perf_counter(); fn(*args); torch.cuda.synchronize()
    return time.perf_counter() - t


def network(batch):
    model._initialize_batch(batch)
    with torch.no_grad():
        return model.forward_step(batch, decoder_type="body")


records = {"end_to_end": [], "network": []}
for index in people: end_to_end(index)                      # warm-up pass
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
for rep in range(REPS):
    for index in people:
        records["end_to_end"].append({"repetition": rep, "frame_index": index, "bodies": len(people[index][0]), "seconds": timed(end_to_end, index)})
peak_e2e = torch.cuda.max_memory_allocated() / 2**30
batches = {index: prepared(index) for index in people}
for index in people: network(batches[index])
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
base = torch.cuda.memory_allocated() / 2**30
for rep in range(REPS):
    for index in people:
        records["network"].append({"repetition": rep, "frame_index": index, "bodies": len(people[index][0]), "seconds": timed(network, batches[index])})
peak_net = torch.cuda.max_memory_allocated() / 2**30
bodies = sum(len(v[0]) for v in people.values())
summary = {}
for scope, rows in records.items():
    per_rep = [sum(r["seconds"] for r in rows if r["repetition"] == rep) for rep in range(REPS)]
    calls = np.array([r["seconds"] for r in rows])
    summary[scope] = {"bodies": bodies, "forwards_per_repetition": len(people), "repetitions": REPS,
                      "seconds_all_bodies_median": float(np.median(per_rep)), "seconds_all_bodies_min": float(min(per_rep)), "seconds_all_bodies_max": float(max(per_rep)),
                      "ms_per_body_median": float(np.median(per_rep) / bodies * 1000), "ms_per_body_min": float(min(per_rep) / bodies * 1000), "ms_per_body_max": float(max(per_rep) / bodies * 1000),
                      "ms_per_call_median": float(np.median(calls) * 1000), "ms_per_call_min": float(calls.min() * 1000), "ms_per_call_max": float(calls.max() * 1000)}
summary["memory_gib"] = {"allocated_after_load": weights_gib, "peak_allocated_end_to_end": peak_e2e, "allocated_before_network_runs_with_113_prepared_batches": base, "peak_allocated_network": peak_net}
meta = {"implementation": "facebookresearch/sam-3d-body@b5c765a0d89d789985e186d396315e7590887b94", "inference_type": "body", "backbone_dtype": str(model.backbone_dtype),
        "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "cudnn_sdp_enabled": torch.backends.cuda.cudnn_sdp_enabled(), "checkpoint_snapshot": C.SNAP}
os.makedirs("performance", exist_ok=True)
json.dump({"meta": meta, "summary": summary, "records": records}, open("performance/reference.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
