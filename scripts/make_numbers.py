"""Generate the tables of numbers.md from the raw JSON files of the bundle.

Usage: python make_numbers.py > ../numbers.generated.md
Every table names the files it is computed from.
"""

from __future__ import annotations

import glob
import json
import os

EVIDENCE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {"small": "DA3-SMALL", "base": "DA3-BASE", "large": "DA3-LARGE", "large11": "DA3-LARGE-1.1", "giant": "DA3-GIANT", "giant11": "DA3-GIANT-1.1"}
SERVED = ("small", "base", "large11", "giant11")
PRECISIONS = ("fp32", "bf16", "fp16")


def load(path):
    return json.load(open(os.path.join(EVIDENCE, path)))


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("| " + " | ".join("---" for _ in header) + " |")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    print()


def sci(value):
    return "0" if value == 0 else f"{value:.1e}"


env = load("environment.json")
print("## Environment\n")
print("Source: `environment.json`.\n")
table(["Item", "Value"], [
    ["vLLM-Omni commit measured", f"`{env['vllm_omni']['measured_commit']}`"],
    ["vLLM-Omni final commit", f"`{env['vllm_omni']['final_commit']}` (differs from the measured one only in: {', '.join(env['vllm_omni']['files_changed_between_measured_and_final']) or 'nothing'})"],
    ["Base commit", f"`{env['vllm_omni']['base_commit']}`"],
    ["Reference", f"{env['reference']['repository']} at `{env['reference']['commit']}`, unmodified"],
    ["GPU", env["environment"]["gpu"]],
    ["Software", f"{env['os']}, Python {env['environment']['python']}, PyTorch {env['environment']['torch']} (CUDA {env['environment']['cuda']}, cuDNN {env['environment']['cudnn']}), vLLM {env['environment']['vllm']}, PyAV {env['environment']['av']}, OpenCV {env['environment']['opencv']}"],
])
table(["Repository", "Snapshot revision", "model.safetensors SHA-256", "Bytes"],
      [[f"`{repo}`", f"`{c['snapshot_revision']}`", f"`{c['model_safetensors_sha256']}`", c["model_safetensors_bytes"]] for repo, c in env["checkpoints"].items()])
table(["Input", "File", "SHA-256"], [[name, f"`{c['file']}`", f"`{c['sha256']}`"] for name, c in env["inputs"].items()])

print("## Parity with the reference at input_size 504\n")
print("Source: `parity/parity_504_<model>.json` (script `scripts/parity.py`). Same process, identical input tensors. "
      "Cells give the largest absolute difference over depth, confidence, extrinsics and intrinsics; `0` means every one of the four tensors is bit-identical.\n")
rows, flips = [], {"bf16": [], "fp16": []}
for tag in NAMES:
    r = load(f"parity/parity_504_{tag}.json")
    for clip, e in r["clips"].items():
        cells = []
        for name in PRECISIONS:
            c = e["port_vs_reference"][name]
            worst = max(c[key]["max_abs"] for key in ("depth", "conf", "extrinsics", "intrinsics"))
            cells.append(("0" if c["bit_identical"] else sci(worst)))
        rows.append([NAMES[tag], clip, e["views"], "x".join(map(str, e["resize_steps"][1])), "yes" if e["preprocessing_identical"] else "NO", *cells,
                     f"{r['load']['loaded']} / {r['load']['skipped']} / {r['load']['checkpoint_tensors']}"])
        d = e["default_view_set"]
        cells = ["0" if d["port_vs_reference"][name]["bit_identical"] else sci(max(d["port_vs_reference"][name][key]["max_abs"] for key in ("depth", "conf", "extrinsics", "intrinsics")))
                 for name in PRECISIONS]
        rows.append([NAMES[tag], clip, d["views"], "x".join(map(str, e["resize_steps"][1])), "yes" if d["preprocessing_identical"] else "NO", *cells, ""])
table(["Model", "Clip", "Views", "Network HxW", "Preprocessing byte-identical", "FP32", "BF16 autocast", "FP16 autocast", "Tensors loaded / skipped / in checkpoint"], rows)

print("## Parity above input_size 504 (Large-1.1 at 1008)\n")
print("Source: `parity/parity_1008_large11.json`, `parity/parity_1008_notf32_large11.json`, `parity/head_chunk_1008_large11.json`. "
      "Above 504 the port's depth head decodes fewer views per chunk than the reference's 8; the encoder and the camera decoder are unchanged.\n")
rows = []
for label, name in (("default (TF32 convolutions on)", "parity_1008_large11.json"), ("TF32 disabled", "parity_1008_notf32_large11.json")):
    if not os.path.exists(os.path.join(EVIDENCE, "parity", name)):
        continue
    r = load(f"parity/{name}")
    for clip, e in r["clips"].items():
        for prec in PRECISIONS:
            c = e["port_vs_reference"][prec]
            rows.append([label, clip, "x".join(map(str, e["resize_steps"][1])), prec.upper(), sci(max(c["extrinsics"]["max_abs"], c["intrinsics"]["max_abs"])),
                         sci(c["depth"]["mean_rel"]), sci(c["depth"]["max_rel"]), sci(c["conf"]["mean_rel"]), sci(c["conf"]["max_rel"])])
table(["Runtime", "Clip", "Network HxW", "Precision", "Cameras max abs diff", "Depth mean rel", "Depth max rel", "Confidence mean rel", "Confidence max rel"], rows)
if os.path.exists(os.path.join(EVIDENCE, "parity", "head_chunk_1008_large11.json")):
    r = load("parity/head_chunk_1008_large11.json")
    rows = []
    for clip, e in r["clips"].items():
        for mode, chunks in e["tf32"].items():
            for chunk, c in chunks.items():
                note = "port's choice" if int(chunk) == e["port_chunk_size"] else "reference's" if chunk == "8" else "all views" if int(chunk) == e["views"] else ""
                rows.append([clip, "x".join(map(str, e["network_hw"])), mode, chunk, note, sci(c["max_rel_vs_chunk_1"]), sci(c["mean_rel_vs_chunk_1"]), len(c["views_above_1e-2"])])
    print("The port's own head on the same encoder features, by number of views decoded together (depth against one view at a time):\n")
    table(["Clip", "Network HxW", "TF32 convolutions", "Views per chunk", "", "Max rel", "Mean rel", "Views off by more than 1e-2"], rows)

print("## Precision: drift against FP32 and reference-view picks (input_size 504)\n")
print("Source: `parity/parity_504_<model>.json`. Depth drift is the relative L2 difference against the FP32 output of the same implementation. "
      "\"Fixed view\" forces the reference view FP32 picked, so only arithmetic differs; \"free\" lets each precision pick its own.\n")
rows = []
for tag in NAMES:
    r = load(f"parity/parity_504_{tag}.json")
    for clip, e in r["clips"].items():
        views = {name: e["port_vs_reference"][name]["reference_view"]["port"] for name in PRECISIONS}
        fixed, free = e["drift_vs_fp32_fixed_reference_view"], e["drift_vs_fp32_free_reference_view"]
        for name in ("bf16", "fp16"):
            flips[name].append((tag, clip, views[name] != views["fp32"]))
        rows.append([NAMES[tag], clip, views["fp32"], views["bf16"], views["fp16"], sci(fixed["port_fp16"]["depth_rel_l2"]), sci(fixed["port_bf16"]["depth_rel_l2"]),
                     sci(free["port_fp16"]["depth_rel_l2"]), sci(free["reference_bf16"]["depth_rel_l2"]), sci(free["port_fp16"]["fx_max_rel"]), sci(free["reference_bf16"]["fx_max_rel"])])
table(["Model", "Clip", "Ref view FP32", "Ref view BF16", "Ref view FP16", "FP16 drift, fixed view", "BF16 drift, fixed view", "FP16 drift, free (served default)",
       "BF16 drift, free (reference default)", "FP16 fx max rel, free", "BF16 fx max rel, free"], rows)
for name in ("bf16", "fp16"):
    served = [f for f in flips[name] if f[0] in SERVED]
    print(f"- {name.upper()} picked another reference view than FP32 in {sum(f[2] for f in served)} of {len(served)} runs of the four served sizes "
          f"(Small, Base, Large-1.1, Giant-1.1) and in {sum(f[2] for f in flips[name])} of {len(flips[name])} runs of all six repositories.")
print()

print("## Focal lengths: camera decoder against the reference's ray head (FP32, input_size 504)\n")
print("Source: `parity/parity_504_<model>.json` (`focal_camera_decoder`, `focal_reference_ray_head_fp32`). The ray head is part of the reference only.\n")
rows = []
for tag in NAMES:
    r = load(f"parity/parity_504_{tag}.json")
    for clip, e in r["clips"].items():
        cam, ray = e["focal_camera_decoder"]["fp32"], e["focal_reference_ray_head_fp32"]
        rows.append([NAMES[tag], clip, "x".join(map(str, e["resize_steps"][1])), f"{cam['fy_over_fx_mean']:.3f} ({cam['fy_over_fx_min']:.3f} to {cam['fy_over_fx_max']:.3f})",
                     f"{ray['fy_over_fx_mean']:.3f}", f"{cam['fx_mean'] / ray['fx_mean']:.3f}", f"{cam['fy_mean'] / ray['fy_mean']:.3f}"])
table(["Model", "Clip", "Network HxW", "Camera decoder fy/fx mean (range)", "Ray head fy/fx", "fx: decoder / ray head", "fy: decoder / ray head"], rows)

print("## Server responses against the reference on the same decoded frames\n")
print("Source: `server/<model>/comparison.json` (script `scripts/server_compare.py`), responses `server/<model>/<clip>_default.json` and `<clip>_stride<k>_raw.json`, "
      "reference outputs `server/<model>/<clip>_*_reference*.npz`. The reference ran under FP16 autocast, the precision the server uses.\n")
rows, motion_rows, media_rows, latency_rows, first_rows = [], [], [], [], []
for tag in SERVED:
    if not os.path.exists(os.path.join(EVIDENCE, "server", tag, "comparison.json")):
        continue
    cmp, req = load(f"server/{tag}/comparison.json"), load(f"server/{tag}/requests.json")
    for clip, e in cmp["clips"].items():
        d, s = e["default"], e["strided_raw"]
        dc, sc = d["cameras_vs_reference"], s["cameras_vs_reference"]
        v = d["depth_video_vs_reference_rendering"]
        rows.append([NAMES[tag], clip, d["fields"]["num_frames"], sci(dc["intrinsics_max_abs"]), sci(dc["extrinsics_max_abs_excluding_first_view"]),
                     ("yes" if dc["extrinsics_first_is_exact_identity"] else "NO") + f" (reference: within {sci(dc['reference_first_view_distance_from_identity'])})",
                     f"{v['mean_abs_gray_levels']:.2f} ({v['psnr_db']:.1f} dB)", len(s["frame_indices"]), sci(s["depth_vs_reference"]["max_rel"]), sci(s["depth_vs_reference"]["rel_l2"]),
                     sci(s["conf_vs_reference"]["max_rel"]), sci(s["conf_vs_reference"]["rel_l2"]), sci(max(sc["intrinsics_max_abs"], sc["extrinsics_max_abs_excluding_first_view"])),
                     "yes" if s["depth_vs_reference"]["max_rel_after_float16_rounding_of_reference"] == 0 and s["conf_vs_reference"]["max_rel_after_float16_rounding_of_reference"] == 0 else "no"])
        m = d["camera_motion"]
        motion_rows.append([NAMES[tag], clip, m["views"], f"{m['path_length']:.4f}", f"{100 * m['max_center_distance_over_median_depth']:.2f}%", f"{m['rotation_first_to_last_deg']:.2f}",
                            f"{m['rotation_max_from_first_view_deg']:.2f}", f"{m['rotation_step_median_deg']:.3f} / {m['rotation_step_max_deg']:.3f}", f"{m['step_median']:.5f} / {m['step_max']:.5f}",
                            f"{m['fx_mean']:.1f} / {m['fy_mean']:.1f} ({m['fy_over_fx_mean']:.3f})"])
    for m in req["media"]:
        media_rows.append([NAMES[tag], f"`server/{tag}/{m['file']}`", f"{m['width']}x{m['height']}", m["frames_decoded"], f"{m['fps']:.3f}", f"{m['duration_seconds']:.3f}", m["codec"], m["bytes"]])
    for r in req["requests"]:
        kind = {"default": "default (depth video + cameras)", "strided_raw": f"`frame_stride={r['form'].get('frame_stride')}`, `return_depth=true`", "default_raw_not_saved": "default with `return_depth=true`"}[r["kind"]]
        latency_rows.append([NAMES[tag], r["clip"], kind, f"{r['seconds_median']:.2f} ({r['seconds_min']:.2f} to {r['seconds_max']:.2f})", len(r["seconds"]), f"{r['response_bytes'] / 2**20:.1f}"])
    first_rows.append([NAMES[tag], f"{req['first_request_after_startup_seconds']:.1f}", f"{req['gpu0_memory_used_mib_peak'] / 1024:.1f}",
                       "; ".join(f"{x['case']}: {x['status']}" for x in req["errors"]), f"{req['degenerate_max_res_2']['status']} ({req['degenerate_max_res_2']['width']}x{req['degenerate_max_res_2']['height']})"])
table(["Model", "Clip", "Default: views", "Intrinsics max abs diff", "Extrinsics max abs diff (views 1..)", "extrinsics[0] exactly [I\\|0]", "Depth MP4 vs reference rendering: mean abs gray level (PSNR)",
       "Raw: views", "Depth max rel", "Depth rel L2", "Confidence max rel", "Confidence rel L2", "Cameras max abs diff (views 1..)", "Depth and confidence equal the float16-rounded reference"], rows)

print("## Camera motion in the default responses\n")
print("Source: `server/<model>/comparison.json` (`default.camera_motion`). Distances are in the arbitrary scale of the request; the median depth is over all returned maps of the reference run.\n")
table(["Model", "Clip", "Views", "Path length", "Max camera-centre distance from view 0 / median depth", "Rotation first to last (deg)", "Max rotation from view 0 (deg)",
       "Rotation step median / max (deg)", "Translation step median / max", "fx / fy mean (fy/fx)"], motion_rows)

print("## Depth videos\n")
print("Source: `server/<model>/requests.json` (`media`), probed with PyAV after extraction.\n")
table(["Model", "File", "Size", "Frames", "FPS", "Duration (s)", "Codec", "Bytes"], media_rows)

print("## Server latency\n")
print("Source: `server/<model>/requests.json`. Client-side wall time over loopback HTTP, including upload, decoding, the forward pass, encoding and the response; one warm-up request of the same kind, then the listed number of repetitions.\n")
table(["Model", "Clip", "Request", "Median s (min to max)", "Repetitions", "Response MiB"], latency_rows)
table(["Model", "First request after startup (s)", "Peak nvidia-smi memory.used, GPU 0 (GiB)", "Rejected requests (status)", "max_res=2 (status, returned size)"], first_rows)

print("## Head versus reference: one network forward\n")
print("Source: `perf/perf_<model>_<precision>_<side>.json` (script `scripts/perf.py`). Same input tensors (the views a default request samples, input_size 504), same autocast precision, "
      "one process per side, 2 warm-up and 7 timed forwards with `torch.cuda.synchronize`. Peak memory is `torch.cuda.max_memory_allocated` over the timed forwards, weights included.\n")
records = {}
for path in sorted(glob.glob(os.path.join(EVIDENCE, "perf", "perf_*.json"))):
    for r in json.load(open(path))["records"]:
        records[(r["repo"].split("/")[1], r["precision"], r["clip"], r["side"])] = r
rows = []
for tag in SERVED:
    for precision in ("fp16", "bf16"):
        for clip in ("robot", "park"):
            port, ref = records.get((NAMES[tag], precision, clip, "port")), records.get((NAMES[tag], precision, clip, "reference"))
            if not port or not ref:
                continue
            rows.append([NAMES[tag], precision.upper(), clip, port["views"], "x".join(map(str, port["network_hw"])),
                         f"{port['seconds_median']:.3f} ({port['seconds_min']:.3f} to {port['seconds_max']:.3f})", f"{ref['seconds_median']:.3f} ({ref['seconds_min']:.3f} to {ref['seconds_max']:.3f})",
                         f"{port['seconds_median'] / ref['seconds_median']:.2f}", f"{port['peak_allocated_gib']:.2f}", f"{ref['peak_allocated_gib']:.2f}",
                         "yes" if port["depth_sha256"] == ref["depth_sha256"] else "no", "yes" if port["extrinsics_sha256"] == ref["extrinsics_sha256"] else "no"])
table(["Model", "Autocast", "Clip", "Views", "Network HxW", "Port: median s (min to max)", "Reference: median s (min to max)", "Port / reference", "Port peak GiB", "Reference peak GiB",
       "Depth bytes equal", "Extrinsics bytes equal"], rows)

print("## Capacity of the port\n")
print("Source: `capacity/capacity_<model>_<precision>_<label>.json` (script `scripts/capacity.py`). Synthetic inputs; one warm-up forward, then the listed repetitions.\n")
rows = []
for path in sorted(glob.glob(os.path.join(EVIDENCE, "capacity", "capacity_*.json"))):
    data = json.load(open(path))
    for r in data["rows"]:
        if "error" in r:
            rows.append([r["repo"].split("/")[1], r["precision"].upper(), "x".join(map(str, r["network_hw"])), r["views"], r["tokens"], r["error"], "", "", ""])
            continue
        rows.append([r["repo"].split("/")[1], r["precision"].upper(), "x".join(map(str, r["network_hw"])), r["views"], r["tokens"],
                     f"{r['seconds_median']:.3f} ({r['seconds_min']:.3f} to {r['seconds_max']:.3f})", len(r["seconds"]), f"{r['peak_allocated_gib']:.2f}", f"{r['peak_reserved_gib']:.2f}"])
rows.sort(key=lambda row: (row[0], row[1], int(row[2].split("x")[0]) * int(row[2].split("x")[1]), row[3]))
table(["Model", "Autocast", "Network HxW", "Views", "Tokens", "Median s (min to max)", "Repetitions", "Peak allocated GiB", "Peak reserved GiB"], rows)

for path in sorted(glob.glob(os.path.join(EVIDENCE, "offline", "offline_*.json"))):
    r = json.load(open(path))
    print("## Offline `Omni.generate`\n")
    print(f"Source: `offline/{os.path.basename(path)}` and the `.npz` next to it (script `scripts/offline_generate.py`).\n")
    table(["Item", "Value"], [["Call", f"`{r['call']}` on `{r['repo']}`, clip {r['clip']}"], ["Payload keys", ", ".join(r["payload_keys"])],
                              ["Fields", json.dumps(r["fields"])[:300]], ["Depth", json.dumps(r["depth"])], ["Confidence", json.dumps(r["conf"])],
                              ["First extrinsics", json.dumps(r["extrinsics_first"])], ["Load / generate seconds", f"{r['load_seconds']:.1f} / {r['generate_seconds']:.1f}"]])
