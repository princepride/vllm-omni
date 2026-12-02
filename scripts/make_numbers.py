"""Print the tables of numbers.md from the bundle's raw files, each with the file it comes from.

Run from the evidence directory:  python scripts/make_numbers.py > numbers_tables.md   (standard library + numpy)
"""
import csv
import json
import statistics


def load(path):
    return json.load(open(path))


def f(value, digits=4):
    return f"{value:.{digits}f}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(" --- " for _ in header) + "|")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


port = load("performance/port.json")
ref = load("performance/reference.json")
meta = port["meta"]
print("## Environment\n")
table(["Item", "Value", "File"], [
    ["vLLM-Omni commit measured", f"`{open('logs/measured_commit.txt').read().strip()}`", "`logs/measured_commit.txt`, `meta.commit` of the JSON files that carry one"],
    ["Reference implementation", f"`{ref['meta']['implementation']}`, `inference_type=\"{ref['meta']['inference_type']}\"`", "`performance/reference.json`, `reference/reference_run_meta.json`"],
    ["Checkpoint", f"`jetjodh/sam-3d-body-dinov3` revision `{meta['checkpoint_snapshot'].rsplit('/', 1)[-1]}` (ungated copy of `facebook/sam-3d-body-dinov3`)", "`performance/port.json`"],
    ["GPU, driver, memory", meta["gpu"], "`performance/port.json`"],
    ["PyTorch / CUDA", f"{meta['torch']} / {meta['cuda']}", "`performance/port.json`"],
    ["Transformers", meta["transformers"], "`performance/port.json`"],
    ["vLLM", meta["vllm"], "`performance/port.json`"],
    ["Backbone precision", f"{meta['backbone_dtype']} (port), {ref['meta']['backbone_dtype']} (reference)", "both performance files"],
])

print("## Parity: server responses against the reference\n")
print("Source: `parity/server_vs_reference.json` (from `server/*.json` and `reference/*.npz`). Maximum / mean absolute difference over all bodies.\n")
sv = load("parity/server_vs_reference.json")
rows = []
for key, value in sv.items():
    if isinstance(value, dict) and "keypoints_3d" in value and "bodies" in value:
        rows.append([key, value["bodies"]] + [f"{f(value[k]['max'])} / {f(value[k]['mean'])}" for k in ("keypoints_3d", "keypoints_2d", "camera_translation")])
table(["Request vs reference", "Bodies", "3D keypoints (mm)", "2D keypoints (px)", "Translation (mm)"], rows)
meshes = sv["meshes"]
table(["Meshes (`return_vertices=true`, 211 bodies)", "Value"], [[k, json.dumps(v)] for k, v in meshes.items()])
print("Other checks in the same file:\n")
conc = sv["concurrent vs sequential (max abs; m, px, m)"]
worst = max(v["keypoints_3d"] for rep in conc.values() for v in rep.values())
still = sv["still image vs frame 40 of the video request (max abs; m, px, m)"]
table(["Check", "Value"], [
    ["Two concurrent requests vs the same requests in sequence, 3 repetitions, largest 3D keypoint difference", f"{worst * 1000:.4f} mm"],
    ["Still image (PNG of frame 40) vs frame 40 of the video request, 3D keypoints", f"{still['keypoints_3d'] * 1000:.4f} mm"],
    ["Still image response `width`, `height`, `num_frames`, `fps`", json.dumps(sv["still image response"])],
    ["Reprojection of `keypoints_3d + camera_translation` with the request's K vs `keypoints_2d`", f"{[v for k, v in sv.items() if k.startswith('reprojection')][0]:.2e} px"],
    ["Degenerate boxes (one-pixel box, box collapsing in float32)", "; ".join(f"{k}: finite={v['all_finite']}" for k, v in sv["degenerate boxes"].items())],
])

print("## Attribution\n")
print("Source: `parity/attribution.json`. 211 bodies; maximum / mean against the reference outputs.\n")
at = load("parity/attribution.json")
rows = [[key, f"{f(v['keypoints_3d']['max'])} / {f(v['keypoints_3d']['mean'])}", f"{f(v['keypoints_2d']['max'])} / {f(v['keypoints_2d']['mean'])}",
         f"{f(v['camera_translation']['max'])} / {f(v['camera_translation']['mean'])}"] for key, v in at.items() if isinstance(v, dict) and "keypoints_3d" in v]
table(["Run", "3D keypoints (mm)", "2D keypoints (px)", "Translation (mm)"], rows)
bb = [v for k, v in at.items() if k.startswith("backbone")][0]
table(["Backbone: Transformers DINOv3 vs reference torch.hub DINOv3 (BF16)", "Crops", "Feature values", "Differing values"],
      [[k, v["crops"], f"{v['feature_values']:,}", v["differing_values"]] for k, v in bb.items()])

print("## Batch invariance\n")
print("Source: `parity/batch_invariance.json`. Largest difference over 211 bodies.\n")
bi = load("parity/batch_invariance.json")
rows = []
for config in ("boxes_default", "masks_default"):
    for key, v in bi[config].items():
        if isinstance(v, dict):
            rows.append([config, key, f(v["keypoints_3d_max_mm"]), f(v["camera_translation_max_mm"]), f(v["keypoints_2d_max_px"])])
table(["Request", "Comparison", "3D keypoints (mm)", "Translation (mm)", "2D keypoints (px)"], rows)
per = bi["masks_default"]["production estimate (chunks of 64) vs single crops"]["keypoints_3d_max_mm_per_forward"]
print("With masks, per forward of the production run: " + ", ".join(f"{k}: {f(v)} mm" for k, v in per.items()) + ".\n")

print("### Mask encoder across batch sizes\n")
print("Source: `parity/mask_residual.json`. Output of each layer of the mask encoder for the 211 mask crops, in a batch vs one crop at a time.\n")
mr = load("parity/mask_residual.json")
rows = []
for mode in ("cudnn_enabled", "cudnn_disabled"):
    for key, layers in mr[mode].items():
        differing = {name: v for name, v in layers.items() if v["differing_values"]}
        first = next(iter(differing), None)
        last = list(layers)[-1]
        rows.append([mode, key, "none" if first is None else first, f"{layers[last]['max_abs']:.2e}", f"{layers[last]['differing_values']:,} of {layers[last]['values']:,}"])
table(["Convolutions", "Comparison", "First differing layer", "Max abs difference of the mask embedding", "Differing values"], rows)

print("## Performance: this port against the reference\n")
print("Sources: `performance/reference.json`, `performance/port.json` (raw per-call records under `records`). Same 211 crops with masks, BF16, warm, "
      f"{port['summary']['end_to_end']['repetitions']} repetitions, `torch.cuda.synchronize()` around every timed call. Per body: median (min to max) over repetitions.\n")


def perf_row(label, batching, s, peak):
    return [label, batching, s["forwards_per_repetition"], f"{f(s['ms_per_body_median'], 2)} ({f(s['ms_per_body_min'], 2)} to {f(s['ms_per_body_max'], 2)})",
            f"{f(s['ms_per_call_median'], 1)} ({f(s['ms_per_call_min'], 1)} to {f(s['ms_per_call_max'], 1)})", f(peak, 2)]


ps, rs = port["summary"], ref["summary"]
table(["Implementation and scope", "Batching", "Calls per repetition", "ms per body", "ms per call", "Peak allocated (GiB)"], [
    perf_row("Reference, network (`forward_step`)", "people of one frame (1 or 2)", rs["network"], rs["memory_gib"]["peak_allocated_network"]),
    perf_row("Reference, end to end (`process_one_image`)", "people of one frame (1 or 2)", rs["end_to_end"], rs["memory_gib"]["peak_allocated_end_to_end"]),
    perf_row("Port, network (`_run_network`)", "1", ps["network/batch_1"], ps["memory_gib"]["peak_allocated_network/batch_1"]),
    perf_row("Port, network (`_run_network`)", "people of one frame (1 or 2)", ps["network/per_frame"], ps["memory_gib"]["peak_allocated_network/per_frame"]),
    perf_row("Port, network (`_run_network`)", "64 (production)", ps["network/chunk_64"], ps["memory_gib"]["peak_allocated_network/chunk_64"]),
    perf_row("Port, end to end (`estimate`, whole clip)", "64 (production)", ps["end_to_end"], ps["memory_gib"]["peak_allocated_end_to_end"]),
])
print(f"Allocated after load: reference {f(rs['memory_gib']['allocated_after_load'], 2)} GiB, port {f(ps['memory_gib']['allocated_after_load'], 2)} GiB. "
      f"The reference's network peak includes {rs['memory_gib']['allocated_before_network_runs_with_113_prepared_batches'] - rs['memory_gib']['allocated_after_load']:.2f} GiB of "
      "prepared input batches held on the GPU by the measurement; its end-to-end peak does not.\n")

print("## Capacity: one forward against the number of crops\n")
for label, path in (("BF16 backbone (default)", "capacity/forward_capacity.json"), ("FP32 backbone (`--dtype float32`)", "capacity/forward_capacity_float32.json")):
    cap = load(path)
    print(f"{label}. Source: `{path}`. Allocated after load: {f(cap['allocated_after_load_gib'], 2)} GiB. Median (min to max) of {len(cap['forward'][0]['seconds'])} forwards.\n")
    table(["Crops", "ms per forward", "ms per body", "Peak allocated (GiB)", "Reserved (GiB)"],
          [[r["crops"], f"{r['seconds_median'] * 1000:.1f} ({r['seconds_min'] * 1000:.1f} to {r['seconds_max'] * 1000:.1f})", f(r["ms_per_body_median"], 2),
            f(r["peak_allocated_gib"], 2), f(r["reserved_gib"], 2)] for r in cap["forward"]])

print("## Server\n")
print("Sources: `server/timings.tsv` (curl `time_total`, every repetition), `server/gpu_memory.log`, `server/startup.txt`, `server/serve.log`.\n")
timings = {}
for row in csv.DictReader(open("server/timings.tsv"), delimiter="\t"):
    timings.setdefault(row["request"], []).append((float(row["seconds"]), int(row["bytes"]), row["http"]))
rows = []
for name, values in timings.items():
    seconds = [v[0] for v in values]
    rows.append([name, len(values), ",".join(sorted({v[2] for v in values})), f"{statistics.median(seconds):.3f} ({min(seconds):.3f} to {max(seconds):.3f})", f"{values[0][1]:,}"])
table(["Request", "Repetitions", "HTTP", "Seconds, median (min to max)", "Response bytes"], rows)
print("```\n" + open("server/startup.txt").read().strip() + "\n" + open("server/gpu_memory.log").read().strip() + "\n```\n")
print("Invalid requests (`server/errors.txt`):\n\n```\n" + open("server/errors.txt").read().strip() + "\n```\n")

print("## Statistics behind the documentation's caveats\n")
print("Source: `parity/server_stats.json` (from the server's responses).\n")
st = load("parity/server_stats.json")
fl = st["focal length"]
table(["Focal length: default vs estimated, boxes only, 211 bodies", "Value"], [
    ["Focal lengths (px)", f"{fl['focal_default_px']:.1f} and {fl['focal_estimated_px']:.1f}, ratio {fl['focal_ratio']:.3f}"],
    ["Distance ratio divided by focal ratio, mean (min to max)", "{mean:.3f} ({min:.3f} to {max:.3f})".format(**fl["distance_ratio_over_focal_ratio"])],
    ["Root-relative body keypoints, mean distance per body (mm): mean, median, max", "{mean:.1f}, {median:.1f}, {max:.1f}".format(**fl["root_relative_body_keypoints_mean_distance_mm"])],
    ["2D body keypoints, mean distance per body (px): mean, median, max", "{mean:.2f}, {median:.2f}, {max:.2f}".format(**fl["body_keypoints_2d_mean_distance_px"])],
])
rows = []
for request, people in st["frame-to-frame jitter of the hip midpoint"].items():
    for person, v in people.items():
        rows.append([request, person, "all", v["triples"], f(v["deviation_mm_median"], 1), f(v["deviation_mm_p95"], 1), f(v["deviation_mm_max"], 1)])
        for subset in ("box inside the frame", "box touching the frame border"):
            if subset in v:
                s = v[subset]
                rows.append([request, person, f"{subset} (worst frame {s['worst_frame']})", s["triples"], f(s["deviation_mm_median"], 1), f(s["deviation_mm_p95"], 1), f(s["deviation_mm_max"], 1)])
table(["Request", "Person", "Frames", "Triples", "Median (mm)", "95th percentile (mm)", "Max (mm)"], rows)

print("## Event loop\n")
print("Source: `capacity/event_loop_stall.json`. Work done in a worker thread; the stall is the longest gap between wake-ups of a 5 ms ticker on the event loop.\n")
groups = {}
for r in load("capacity/event_loop_stall.json"):
    key = (r["step"], r.get("instances", r.get("bodies")), round(r.get("json_mib", r.get("response_mib")), 1))
    groups.setdefault(key, []).append(r)
table(["Step", "Instances or bodies", "JSON (MiB)", "Seconds", "Longest stall (s)"],
      [[k[0], k[1], k[2], f"{min(r['seconds'] for r in v):.2f} to {max(r['seconds'] for r in v):.2f}",
        f"{min(r['longest_loop_stall_s'] for r in v):.3f} to {max(r['longest_loop_stall_s'] for r in v):.3f}"] for k, v in groups.items()])

print("## Offline `Omni.generate`\n")
off = load("server/offline_generate.json")
print("Source: `server/offline_generate.json`, `logs/offline_generate.log`; the returned payloads are `offline/video_as_file_path.npz` (with meshes), "
      "`offline/video_as_array.npz` and `offline/video_as_list_of_frames.npz`.\n")
rows = [["file path (masks, meshes)", f"{off['seconds_first_call']:.2f}", f"{f(off['vs_reference_masks_default']['keypoints_3d']['max'])} mm vs the reference"]]
rows += [[k, f"{v['seconds']:.2f}", f"{f(v['keypoints_3d_max_abs_mm_vs_file_path_call'])} mm vs the file-path call; fps {v['fps']}"] for k, v in off["other_video_inputs"].items()]
table(["Video given as", "Seconds", "3D keypoints, largest difference"], rows)

print("## Tracker boxes stretched by stray mask pixels\n")
sb = load("parity/stretched_boxes.json")
print(f"Source: `parity/stretched_boxes.json` (per-instance rows under `per_stretched_instance`). {sb['stretched_instances']} of {sb['instances']} SAM 3 boxes overlap the box of "
      f"their mask's largest connected component by less than {sb['iou_below_which_a_box_counts_as_stretched']} IoU; {sb['stretched_instances_with_iou_below_0.5']} by less than 0.5. "
      f"{sb['instances_whose_box_is_the_box_of_the_whole_mask']} of {sb['instances']} boxes are exactly the box of the whole mask. "
      "The request was repeated with the stretched boxes replaced by the main-component boxes (`inputs/frames_main_component_boxes.json`).\n")
rows = []
for request, v in sb["requests"].items():
    moved, other = v["hip_midpoint_moved_by_the_remedy_on_stretched_instances"], v["hip_midpoint_moved_on_all_other_instances"]
    dev = v["deviation_from_neighbouring_frames_on_stretched_instances"]
    rows.append([request, f"{moved['median_mm']:.1f} / {moved['p95_mm']:.1f} / {moved['max_mm']:.1f}", f"{other['max_mm']:.4f}",
                 "{median_mm:.1f} / {p95_mm:.1f} / {max_mm:.1f}".format(**dev["given_boxes"]), "{median_mm:.1f} / {p95_mm:.1f} / {max_mm:.1f}".format(**dev["main_component_boxes"])])
table(["Request", "Hip midpoint moved on the 39 stretched instances (mm): median / p95 / max", "Largest move on the other 172 (mm)",
       "Deviation from neighbouring frames, given boxes (mm): median / p95 / max", "The same with main-component boxes"], rows)

print("## Server with `--dtype float32`\n")
print("Sources: `server_float32/` (command, log, responses, timings, memory), `parity/server_float32_vs_reference.json`. Reference: the BF16 reference outputs.\n")
print("```\n" + open("server_float32/command.txt").read().strip() + "\n" + open("server_float32/startup.txt").read().strip() + "\n" + open("server_float32/gpu_memory.log").read().strip() + "\n```\n")
f32 = load("parity/server_float32_vs_reference.json")
times = {}
for row in csv.DictReader(open("server_float32/timings.tsv"), delimiter="\t"):
    times.setdefault(row["request"], []).append((float(row["seconds"]), row["http"]))
table(["Request", "HTTP", "Seconds per repetition", "3D keypoints vs BF16 reference (mm), max / mean", "2D keypoints (px)", "Translation (mm)"],
      [[name, ",".join(sorted({v[1] for v in values})), ", ".join(f"{v[0]:.2f}" for v in values)] +
       [f"{f(f32[f'{name} vs reference'][k]['max'])} / {f(f32[f'{name} vs reference'][k]['mean'])}" for k in ("keypoints_3d", "keypoints_2d", "camera_translation")] for name, values in times.items()])

print("## Hub id instead of a local directory\n")
print("Sources: `server_hub_id/command.txt`, `server_hub_id/serve.log`, `server_hub_id/startup.txt`, `provenance/hub_download_helpers.json`.\n")
errors = [line.strip() for line in open("server_hub_id/serve.log") if line.startswith(("ValueError", "RuntimeError", "OSError"))]
print("```\n" + open("server_hub_id/command.txt").read().strip() + "\n" + open("server_hub_id/startup.txt").read().strip() + "\n" + (errors[-1] if errors else "") + "\n```\n")
print("The three Hub calls behind a repository id, run against the same repository outside the server with an empty cache:\n")
hub = load("provenance/hub_download_helpers.json")
table(["Call", "Seconds", "Bytes", "SHA-256"], [[f"`{name}`", f"{v['seconds']:.1f}", v["bytes"] if not isinstance(v["bytes"], list) else v["bytes"][0],
                                                 v["sha256"] if not isinstance(v["sha256"], list) else v["sha256"][0]] for name, v in hub["calls"].items()])

print("## Provenance\n")
print("Rig asset against the MHR release (`provenance/mhr_rig.txt`, from `scripts/provenance_mhr_rig.py`):\n")
print("```\n" + "".join(open("provenance/mhr_rig.txt").readlines()[:8]).strip() + "\n```\n")
tree = load("provenance/hub_tree_comparison.json")
print(f"Official repository against the ungated copy (`provenance/hub_tree_comparison.json`, from `scripts/provenance_hub_listing.py`; listings fetched anonymously): "
      f"`{tree['official repository']['id']}` at `{tree['official repository']['revision']}` (gated: {tree['official repository']['gated']}), "
      f"`{tree['copy repository']['id']}` at `{tree['copy repository']['revision']}` (gated: {tree['copy repository']['gated']}).\n")
table(["File", "Official: bytes, git blob", "Copy: bytes, git blob", "Identical"],
      [[f"`{path}`"] + [("not listed" if v[side] is None else f"{v[side]['size']}, `{v[side]['git_blob']}`") for side in ("official", "copy")] + [v["identical"]] for path, v in tree["files"].items()])
print("For the two LFS files the blob is the LFS pointer, which holds the SHA-256 and size of the file; the Hub masks the SHA-256 itself for the gated repository. "
      "The pointer blob id recomputed from the copy's SHA-256 and size equals both listings (`pointer_blob_recomputed_from_the_copy_sha256_and_size`).\n")
print("Wheel contents (`provenance/wheel_sam_licensed_files.txt`):\n")
print("```\n" + open("provenance/wheel_sam_licensed_files.txt").read().strip() + "\n```\n")
