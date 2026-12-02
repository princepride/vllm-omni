"""Write numbers.md: an introduction, the tables of make_numbers.py, the documentation's figures against this run, and
the checks on the final commit.

Every figure the API page and the recipe quote is listed with the value of this bundle's run and marked "within" or
"OUTSIDE" by the bounds written next to it here; a rounded figure counts as within when the run rounds to it.
Run from the evidence directory:  python scripts/make_numbers_md.py   (standard library only; calls make_numbers.py)
"""
import csv, json, re, statistics, subprocess, sys

L = lambda p: json.load(open(p))
sv, at, bi, st = L("parity/server_vs_reference.json"), L("parity/attribution.json"), L("parity/batch_invariance.json"), L("parity/server_stats.json")
cap, cap32, sb, port, ref = L("capacity/forward_capacity.json"), L("capacity/forward_capacity_float32.json"), L("parity/stretched_boxes.json"), L("performance/port.json"), L("performance/reference.json")
stall = L("capacity/event_loop_stall.json")
t = {}
for r in csv.DictReader(open("server/timings.tsv"), delimiter="\t"):
    t.setdefault(r["request"], []).append(float(r["seconds"]))
med = lambda name: statistics.median(t[name])
row = {r["crops"]: r for r in cap["forward"]}
row32 = {r["crops"]: r for r in cap32["forward"]}
vs = lambda name, field: sv[f"{name} vs reference"][field]["max"]
att = lambda prefix, field="keypoints_3d", stat="max": [v[field][stat] for k, v in at.items() if prefix in k]
conc = max(v["keypoints_3d"] for rep in sv["concurrent vs sequential (max abs; m, px, m)"].values() for v in rep.values()) * 1000
prod = "production estimate (chunks of 64) vs single crops"
jit = st["frame-to-frame jitter of the hip midpoint"]["masks_intrinsics"]
serve = re.sub(r"\x1b\[[0-9;]*m", "", open("server/serve.log").read())
stamp = lambda pattern: [int(x) for x in re.search(r"(\d\d):(\d\d):(\d\d)[^\n]*" + pattern, serve).groups()]
h1, m1, s1 = stamp("Loading weights took"); h2, m2, s2 = stamp("warm-up done")
warm = (h2 * 3600 + m2 * 60 + s2) - (h1 * 3600 + m1 * 60 + s1)
startup = int(re.search(r"(\d+) s", open("server/startup.txt").read()).group(1))
finished = sorted(v[0] for k, v in t.items() if k.startswith("concurrent"))
stalls = lambda step, size: [r["longest_loop_stall_s"] for r in stall if r["step"] == step and round(r.get("json_mib", r.get("response_mib"))) == size]
gpu = [int(x) for x in re.findall(r"(\d+) MiB", open("server/gpu_memory.log").read())]
moved = lambda request: sb["requests"][request]["hip_midpoint_moved_by_the_remedy_on_stretched_instances"]
f16 = sv["meshes"]["float16 rounding alone: reference rounded to float16 vs reference (mm)"]
fl = st["focal length"]
sizes = {r["request"]: int(r["bytes"]) for r in csv.DictReader(open("server/timings.tsv"), delimiter="\t") if r["repetition"] == "0"}
mesh_kb = (sizes["masks_intrinsics_vertices"] - sizes["masks_intrinsics"]) / 211 / 1000
ps = port["summary"]
bi_other = max(bi[c][k]["keypoints_3d_max_mm"] for c in ("boxes_default", "masks_default") for k in bi[c] if isinstance(bi[c][k], dict) and "repeated" not in k
               and not (c == "masks_default" and k == prod))
repeat = max(bi[c]["same request repeated"]["keypoints_3d_max_mm"] for c in ("boxes_default", "masks_default"))

ROWS = []


def check(says, shown, *within):
    """One documentation figure: its wording, the run's value(s) as text, and the conditions that make it hold."""
    ROWS.append([says, shown, "within" if all(within) else "OUTSIDE"])


def between(value, low, high):
    """Whether a value, or every value of a list, lies in [low, high]."""
    return all(low <= v <= high for v in (value if isinstance(value, (list, tuple)) else [value]))


ms = lambda n: row[n]["seconds_median"] * 1000
boxes, masks = ("boxes_default", "boxes_single_intrinsics"), ("masks_default", "masks_intrinsics")
worst = lambda names, field: max(vs(n, field) for n in names)
a_mean, a_max, a_t = att("vLLM's attention", stat="mean"), max(att("vLLM's attention")), max(att("vLLM's attention", "camera_translation"))
f_mean, f_max, f_t = att("FP32", stat="mean"), max(att("FP32")), max(att("FP32", "camera_translation"))
j0, j1 = jit["id 0"]["box inside the frame"], jit["id 1"]["box inside the frame"]
jmax = max(jit[p]["deviation_mm_max"] for p in jit)
ratio = fl["distance_ratio_over_focal_ratio"]
decode7, decode36, decode17, render = stalls("decode+validate frames", 7), stalls("decode+validate frames", 36), stalls("decode+validate frames", 17), stalls("render response", 30)
m, mb = moved("masks_intrinsics"), moved("boxes_default")
body_kb = sizes["masks_intrinsics"] / 211 / 1000
rn, re2e = ref["summary"]["network"]["ms_per_body_median"], ref["summary"]["end_to_end"]["ms_per_body_median"]
b1, pf, c64, e2e = (ps[k]["ms_per_body_median"] for k in ("network/batch_1", "network/per_frame", "network/chunk_64", "end_to_end"))

check("Request with boxes only: 1.9 s", f"{med('boxes_default'):.2f} s", between(med("boxes_default"), 1.85, 1.95))
check("Request with boxes and masks: 1.9 to 2.0 s", f"{med('masks_default'):.2f} s ({med('masks_intrinsics'):.2f} s with intrinsics)", between([med("masks_default"), med("masks_intrinsics")], 1.85, 2.05))
check("Request with meshes: about 2.6 s", f"{med('masks_intrinsics_vertices'):.2f} s", between(med("masks_intrinsics_vertices"), 2.5, 2.7))
check("Still image, two people: 0.12 s", f"{med('still'):.3f} s", between(med("still"), 0.115, 0.125))
check("Responses 1.6 MB, 27.7 MB with meshes, 17 kB for the still image", f"{sizes['boxes_default'] / 1e6:.2f} MB, {sizes['masks_intrinsics_vertices'] / 1e6:.2f} MB, {sizes['still'] / 1e3:.1f} kB",
      between(sizes["boxes_default"] / 1e6, 1.55, 1.65), between(sizes["masks_intrinsics_vertices"] / 1e6, 27.65, 27.75), between(sizes["still"] / 1e3, 16.5, 17.5))
check("A mesh adds about 124 kB; a body without its mesh takes about 7.6 kB", f"{mesh_kb:.1f} kB; {body_kb:.2f} kB", between(mesh_kb, 123, 125), between(body_kb, 7.5, 7.7))
check("About 7 ms per body in full batches", f"{row[64]['ms_per_body_median']:.2f} ms", between(row[64]["ms_per_body_median"], 6.5, 7.5))
check("A single-crop forward takes 70 to 85 ms", f"{ms(1):.1f} ms", between(ms(1), 70, 85))
check("Two concurrent requests: one after about 2 s", f"{finished[0]:.2f} to {finished[2]:.2f} s", between(finished[:3], 1.8, 2.2))
check("Two concurrent requests: the other after 3.7 to 3.9 s", f"{finished[3]:.2f} to {finished[5]:.2f} s", between(finished[3:], 3.65, 3.95))
check("Warm-up from a few seconds to half a minute", f"{warm} s", between(warm, 2, 35))
check("Startup of one and a half to two and a half minutes", f"{startup} s", between(startup, 85, 155))
check("First request after startup 2.6 to 3.5 s", f"{med('first_request_after_startup'):.2f} s", between(med("first_request_after_startup"), 2.55, 3.55))
check("Weights and rig 2.5 GiB; a 64-crop forward peaks at 6.0 GiB; recipe: 9.5 GiB for 128",
      f"{cap['allocated_after_load_gib']:.2f}, {row[64]['peak_allocated_gib']:.2f}, {row[128]['peak_allocated_gib']:.2f} GiB",
      between(cap["allocated_after_load_gib"], 2.45, 2.55), between(row[64]["peak_allocated_gib"], 5.95, 6.05), between(row[128]["peak_allocated_gib"], 9.45, 9.55))
check("Server process held 10 GiB of GPU memory after startup and after the requests", f"{gpu[0]} and {gpu[1]} MiB", between([g / 1024 for g in gpu], 9.5, 10.5))
check("Other requests delayed by about 0.1 s while 4096 instances (7 MiB) are decoded", f"{max(decode7):.2f} s", between(max(decode7), 0.05, 0.15))
check("About half a second for a `frames` part at the size limit", f"{max(decode36):.2f} s at 36 MiB (the limit is 32 MiB); up to {max(decode17):.2f} s at 17 MiB", between(max(decode36), 0.35, 0.65))
check("0.5 to 0.8 s while the response for 4096 bodies is rendered", f"{min(render):.2f} to {max(render):.2f} s", between(render, 0.45, 0.85))
check("Recipe: one forward about 105 ms (8 crops), 245 ms (32), 445 ms (64), 840 ms (128)", f"{ms(8):.0f}, {ms(32):.0f}, {ms(64):.0f}, {ms(128):.0f} ms",
      between(ms(8), 100, 110), between(ms(32), 235, 255), between(ms(64), 430, 460), between(ms(128), 815, 865))
check("Recipe: 7 ms per body at 64 crops, 6.6 ms at 128", f"{row[64]['ms_per_body_median']:.2f} and {row[128]['ms_per_body_median']:.2f} ms",
      between(row[64]["ms_per_body_median"], 6.5, 7.5), between(row[128]["ms_per_body_median"], 6.45, 6.75))
check("Recipe: reference 73 ms network and 126 ms end to end per body, peak 3.5 GiB", f"{rn:.1f} and {re2e:.1f} ms, {ref['summary']['memory_gib']['peak_allocated_end_to_end']:.2f} GiB",
      between(rn, 72.5, 73.5), between(re2e, 125.5, 126.5), between(ref["summary"]["memory_gib"]["peak_allocated_end_to_end"], 3.45, 3.55))
spread = lambda key: f"repetitions {ps[key]['ms_per_body_min']:.1f} to {ps[key]['ms_per_body_max']:.1f} ms, median call {ps[key]['ms_per_call_median']:.1f} ms"
check("Recipe: port about 80 ms per body at batch 1", f"{b1:.1f} ms ({spread('network/batch_1')})", between(b1, 76, 84))
check("Recipe: port about 44 ms per body at the reference's batching", f"{pf:.1f} ms ({spread('network/per_frame')})", between(pf, 42.5, 45.5))
check("Recipe: port about 7 ms per body at 64 crops, 7.4 to 7.7 ms end to end", f"{c64:.2f} ms and {e2e:.2f} ms (repetitions {ps['end_to_end']['ms_per_body_min']:.2f} to {ps['end_to_end']['ms_per_body_max']:.2f} ms)", between(c64, 6.5, 7.5), between(e2e, 7.35, 7.75))
check("Recipe: boxes only within 0.02 mm (3D keypoints, translation) and 0.01 px of the reference",
      f"{worst(boxes, 'keypoints_3d'):.4f} mm, {worst(boxes, 'camera_translation'):.4f} mm, {worst(boxes, 'keypoints_2d'):.4f} px",
      worst(boxes, "keypoints_3d") <= 0.02, worst(boxes, "camera_translation") <= 0.02, worst(boxes, "keypoints_2d") <= 0.01)
check("Recipe: with masks within 0.05 mm and 0.02 px of the reference",
      f"{worst(masks, 'keypoints_3d'):.4f} mm, {worst(masks, 'camera_translation'):.4f} mm, {worst(masks, 'keypoints_2d'):.4f} px",
      worst(masks, "keypoints_3d") <= 0.05, worst(masks, "camera_translation") <= 0.05, worst(masks, "keypoints_2d") <= 0.02)
check("Recipe: two runs of the same request differ by up to 0.001 mm", f"{repeat:.4f} mm", repeat < 0.0015)
check("Recipe: batch invariance below 0.01 mm (boxes at 8, 64, 128; masks at 8, 128)", f"{bi_other:.4f} mm", bi_other < 0.01)
check("Recipe: with masks, 64-crop batches differ from single crops by 0.02 mm", f"{bi['masks_default'][prod]['keypoints_3d_max_mm']:.4f} mm", between(bi["masks_default"][prod]["keypoints_3d_max_mm"], 0.015, 0.025))
check("Recipe: concurrent requests equal sequential ones to less than 0.01 mm", f"{conc:.4f} mm", conc < 0.01)
check("Recipe: vLLM's attention setting moves outputs by 0.25 mm on average, up to 11 mm (17 mm translation)", f"{min(a_mean):.2f} to {max(a_mean):.2f} mm, {a_max:.1f} mm ({a_t:.1f} mm)",
      between(a_mean, 0.2, 0.3), between(a_max, 10.5, 11.5), between(a_t, 16.5, 17.5))
check("Recipe: FP32 backbone 0.4 mm on average, up to 33 mm (22 mm translation)", f"{min(f_mean):.2f} to {max(f_mean):.2f} mm, {f_max:.1f} mm ({f_t:.1f} mm)",
      between(f_mean, 0.35, 0.45), between(f_max, 32.5, 33.5), between(f_t, 21.5, 22.5))
check("Recipe: FP32 64-crop forward 2.4 s instead of 0.45 s, 9.7 GiB peak", f"{row32[64]['seconds_median']:.2f} s, {row[64]['seconds_median']:.2f} s, {row32[64]['peak_allocated_gib']:.2f} GiB",
      between(row32[64]["seconds_median"], 2.35, 2.45), between(row[64]["seconds_median"], 0.43, 0.46), between(row32[64]["peak_allocated_gib"], 9.65, 9.75))
check("Stretched boxes: 39 of 211, 11 beyond twice the area", f"{sb['stretched_instances']} of {sb['instances']}, {sb['stretched_instances_with_iou_below_0.5']}",
      sb["stretched_instances"] == 39, sb["instances"] == 211, sb["stretched_instances_with_iou_below_0.5"] == 11)
check("Stretched boxes: bodies up to 6 cm apart (9 cm without masks); recipe: 13 mm median and 60 mm at most (25 mm and 94 mm without masks)",
      f"{m['median_mm']:.1f} and {m['max_mm']:.1f} mm; {mb['median_mm']:.1f} and {mb['max_mm']:.1f} mm",
      between(m["median_mm"], 12.5, 13.5), between(m["max_mm"], 59.5, 60.5), between(mb["median_mm"], 24.5, 25.5), between(mb["max_mm"], 93.5, 94.5))
check("Jitter of fully visible people: 7 and 20 mm median, up to 30 and 102 mm",
      f"{j1['deviation_mm_median']:.1f} and {j0['deviation_mm_median']:.1f} mm; {j1['deviation_mm_max']:.1f} and {j0['deviation_mm_max']:.1f} mm",
      between(j1["deviation_mm_median"], 6.5, 7.5), between(j0["deviation_mm_median"], 19.5, 20.5), between(j1["deviation_mm_max"], 29.5, 30.5), between(j0["deviation_mm_max"], 101.5, 102.5))
check("Jitter: up to 1.2 m while people leave the frame", f"{jmax:.0f} mm", between(jmax, 1150, 1250))
check("Focal length 629 px instead of 960 px: distance 0.93 to 0.99 times that ratio; keypoints 32 mm apart on average",
      f"{fl['focal_estimated_px']:.1f} and {fl['focal_default_px']:.1f} px; {ratio['min']:.3f} to {ratio['max']:.3f}; {fl['root_relative_body_keypoints_mean_distance_mm']['mean']:.1f} mm",
      between([ratio["min"], ratio["max"]], 0.925, 0.995), between(fl["root_relative_body_keypoints_mean_distance_mm"]["mean"], 31.5, 32.5), between(fl["focal_estimated_px"], 628.5, 629.5))
check("Float16 moves a vertex coordinate by at most 0.5 mm (recipe: 0.08 mm on average)", f"{f16['max']:.3f} mm, {f16['mean']:.3f} mm", f16["max"] <= 0.5, between(f16["mean"], 0.075, 0.085))

head = """# Numbers for the pull request, with their files

Every table from "Environment" to "Provenance" below is printed by
`python scripts/make_numbers.py` from the raw files of this bundle; the file
behind each table is named above it. `python scripts/make_numbers_md.py`
writes this file. All vLLM-Omni measurements are from one run of
`scripts/run_port_measurements.sh` on the final commit of the branch
(`logs/measured_commit.txt`). Inputs: one public clip
(`inputs/park-two-people-dog.mp4`, 124 frames, 480x832, two people) with the
boxes and masks SAM 3 returned for it (211 person instances), passed on
unchanged.

Request names: `boxes_default` (boxes only, default intrinsics),
`masks_default` (boxes and masks, default intrinsics), `masks_intrinsics`
(boxes, masks and one intrinsics matrix per frame), `boxes_single_intrinsics`
(boxes only, one intrinsics matrix), `masks_intrinsics_vertices` (the third
with `return_vertices=true`), `still` (frame 40 as a PNG with its two people).

"""
tables = subprocess.run([sys.executable, "-I", "scripts/make_numbers.py"], capture_output=True, text=True, check=True).stdout
docs = ["## Figures in the documentation against this run\n",
        "The API page (`docs/serving/video_bodies_api.md`) and the recipe (`recipes/facebook/SAM-3D-Body-B300.md`) of the final commit quote the figures below. Timings are given there as ranges "
        "or rounded values, because they differ between runs; the ranges come from earlier runs whose files are not in this bundle. The last column is computed by `scripts/make_numbers_md.py`: "
        "\"within\" when this run's value lies in the stated range or rounds to the stated figure, \"OUTSIDE\" otherwise.\n",
        "| Documentation says | This run | |", "| --- | --- | --- |"] + [f"| {a} | {b} | {c} |" for a, b, c in ROWS]
outside = [a for a, _, c in ROWS if c == "OUTSIDE"]
docs += ["", f"Figures this run falls outside of: {len(outside)}" + ("." if not outside else ": " + "; ".join(outside) + "."), "",
         "The node's CPUs were shared with other jobs during the run; `logs/node_load.txt` has its load average from 00:01:54 UTC on (the run started at 23:44 UTC, `performance/port.json` was "
         "written first). In `performance/port.json` the per-repetition totals of the batch-1, per-frame and end-to-end scopes are spread wider than in the other scopes, while their median "
         "per-call times are not.", "",
         "Not backed by a file in this bundle: the upper ends of the ranges for the warm-up, the startup and the first request after startup, and the 3.0 s for the request with meshes on a shared "
         "GPU (earlier runs); and the general statements that a box much larger than the person or covering two people degrades the result, that a child or a very tall person is placed too far or "
         "too near, and that truncated bodies are completed by guesswork. `PIL` frames for `Omni.generate` are covered by a unit test only.", ""]


def last(path, needle):
    return [line for line in open(path).read().splitlines() if needle in line][-1].strip()


wider = open("checks/pytest_wider_set.txt").read().splitlines()
bad = [line.strip() for line in wider if line.startswith(("FAILED tests/", "ERROR tests/"))]
WIDER = ("tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py tests/entrypoints/openai_api/test_api_server_guards.py tests/model_tests/diffusion/test_alignment.py "
         "tests/diffusion/test_diffusion_output_formatter.py tests/diffusion/lora tests/diffusion/model_loader/test_diffusers_loader.py tests/diffusion/test_diffusion_output_metadata.py "
         "tests/diffusion/models/video_depth_anything tests/entrypoints/openai_api/test_video_server.py tests/entrypoints/test_utils.py tests/diffusion/test_mossimage_registry.py "
         "tests/diffusion/models/qwen_image_21/test_registry.py")
hooks = open("checks/pre_commit.txt").read()
mypy_lines = sorted(set(re.findall(r"vllm_omni/diffusion/(\w+\.py):(\d+): error", hooks)), key=lambda x: (x[0], int(x[1])))
checks = ["## Checks on the final commit\n", f"Commit: `{open('checks/final_commit.txt').read().strip()}`.\n", "| Check | Result | File |", "| --- | --- | --- |",
          f"| Comments added by `git diff 7680212cd...HEAD` outside Markdown (license headers and tool directives exempt) | `{open('checks/added_comments.txt').read().strip()}` | `checks/added_comments.txt` |",
          f"| Classes and functions of the new files without a docstring | `{open('checks/docstrings.txt').read().strip()}` | `checks/docstrings.txt` |",
          f"| `pytest tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py` | {last('checks/pytest_new_tests.txt', ' passed')} | `checks/pytest_new_tests.txt` |",
          f"| Wider set: `pytest {WIDER}` | {last('checks/pytest_wider_set.txt', ' passed')} | `checks/pytest_wider_set.txt` |",
          f"| `pre-commit run --from-ref origin/main --to-ref HEAD` | {hooks.count('Passed')} hooks pass, {hooks.count('Failed')} fail" + (": `mypy-3.10` reports " + str(len(mypy_lines)) + " errors (" +
           ", ".join(f"`{name}:{line}`" for name, line in mypy_lines) + "), all on lines the commit does not touch; CI skips that hook" if mypy_lines else "") +
          " | `checks/pre_commit.txt`, `checks/mypy_preexisting.txt` |",
          f"| `mkdocs build --strict` in a clone of the branch | {last('checks/mkdocs_build_strict.log', 'Documentation built').split('-', 1)[1].strip()}; {open('checks/mkdocs_build_strict.log').read().strip().splitlines()[-1]} | `checks/mkdocs_build_strict.log` |",
          "", "Tests of the wider set that did not pass: " + ("; ".join(bad) if bad else "none") + ".", ""]
if bad:
    checks += ["Errors in `tests/diffusion/lora/test_diffusion_lora.py` and `tests/diffusion/lora/test_images_generations_lora.py` are real-model LoRA end-to-end tests whose engine start-up fails on this "
               "machine while Triton compiles its CUDA helper with `gcc` and `Python.h` is missing (`checks/pytest_wider_set.txt`); they do not load code this change touches.", ""]
open("numbers.md", "w").write(head + tables + "\n".join(docs) + "\n" + "\n".join(checks))
print("numbers.md written;", len(outside), "documentation figure(s) outside:", outside)
