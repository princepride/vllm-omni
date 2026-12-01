"""Print the tables of numbers.md from the raw JSON files of the bundle.

Usage: python summarize.py [parity|perf|capacity|server] ...
"""

from __future__ import annotations

import glob
import json
import os
import sys

EVIDENCE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAGS = ("small", "base", "large", "large11", "giant", "giant11")


def load(path):
    return json.load(open(os.path.join(EVIDENCE, path)))


def parity():
    for path in sorted(glob.glob(os.path.join(EVIDENCE, "parity", "parity_*.json"))):
        r = json.load(open(path))
        print(f"== {os.path.basename(path)}  {r['repo']}@{r['snapshot'][:8]}  input_size {r['input_size']}  loaded {r['load']['loaded']} skipped {r['load']['skipped']} of {r['load']['checkpoint_tensors']}")
        for clip, e in r["clips"].items():
            print(f"  {clip}: {e['views']} views, stride {e['frame_stride']}, {e['resize_steps']}, preprocessing identical {e['preprocessing_identical']}")
            for name, c in e["port_vs_reference"].items():
                print("    %-5s bit-identical %-5s max_abs depth %.1e conf %.1e ext %.1e K %.1e | mean_rel depth %.1e conf %.1e | max_rel depth %.1e conf %.1e | ref view %s" % (
                    name, c["bit_identical"], c["depth"]["max_abs"], c["conf"]["max_abs"], c["extrinsics"]["max_abs"], c["intrinsics"]["max_abs"],
                    c["depth"]["mean_rel"], c["conf"]["mean_rel"], c["depth"]["max_rel"], c["conf"]["max_rel"], list(c["reference_view"].values())))
            free, fixed = e["drift_vs_fp32_free_reference_view"], e["drift_vs_fp32_fixed_reference_view"]
            for label, d in (("free ref_bf16", free["reference_bf16"]), ("free port_fp16", free["port_fp16"]), ("fixed port_bf16", fixed["port_bf16"]), ("fixed port_fp16", fixed["port_fp16"])):
                print("    drift %-15s depth relL2 %.2e mean_rel %.2e | conf relL2 %.2e | ext max_abs %.2e | fx max_rel %.2e | ref views %s" % (
                    label, d["depth_rel_l2"], d["depth"]["mean_rel"], d["conf_rel_l2"], d["extrinsics_anchored_max_abs"], d["fx_max_rel"], d["reference_view"]))
            f = e["focal_camera_decoder"]
            ray = e["focal_reference_ray_head_fp32"]
            print("    fy/fx camera decoder fp32 %.3f (%.3f..%.3f) fp16 %.3f | ray head fp32 %.3f | camdec/ray fx %.3f fy %.3f" % (
                f["fp32"]["fy_over_fx_mean"], f["fp32"]["fy_over_fx_min"], f["fp32"]["fy_over_fx_max"], f["fp16"]["fy_over_fx_mean"], ray["fy_over_fx_mean"],
                f["fp32"]["fx_mean"] / ray["fx_mean"], f["fp32"]["fy_mean"] / ray["fy_mean"]))


def perf():
    rows = {}
    for path in sorted(glob.glob(os.path.join(EVIDENCE, "perf", "perf_*.json"))):
        for record in json.load(open(path))["records"]:
            rows[(record["repo"], record["precision"], record["clip"], record["side"])] = record
    for (repo, precision, clip, side), r in sorted(rows.items()):
        if side != "port":
            continue
        ref = rows.get((repo, precision, clip, "reference"))
        line = "%-30s %s %-5s %3d views %s | port %.3f s (%.3f..%.3f) %.2f GiB" % (repo, precision, clip, r["views"], "x".join(map(str, r["network_hw"])), r["seconds_median"], r["seconds_min"], r["seconds_max"], r["peak_allocated_gib"])
        if ref:
            line += " | reference %.3f s (%.3f..%.3f) %.2f GiB | same depth %s same extrinsics %s" % (ref["seconds_median"], ref["seconds_min"], ref["seconds_max"], ref["peak_allocated_gib"],
                                                                                                    ref["depth_sha256"] == r["depth_sha256"], ref["extrinsics_sha256"] == r["extrinsics_sha256"])
        print(line)


def capacity():
    for path in sorted(glob.glob(os.path.join(EVIDENCE, "capacity", "capacity_*.json"))):
        data = json.load(open(path))
        for r in data["rows"]:
            if "error" in r:
                print(os.path.basename(path), r["network_hw"], r["views"], r["error"])
                continue
            print("%-34s %s %-9s %4d views %6d tokens | %.3f s (%.3f..%.3f, n=%d) | peak %.2f GiB allocated, %.2f reserved | weights %.2f" % (
                r["repo"], r["precision"], "x".join(map(str, r["network_hw"])), r["views"], r["tokens"], r["seconds_median"], r["seconds_min"], r["seconds_max"], len(r["seconds"]),
                r["peak_allocated_gib"], r["peak_reserved_gib"], data["weights_allocated_gib"]))


def server():
    for tag in TAGS:
        if not os.path.exists(os.path.join(EVIDENCE, "server", tag, "requests.json")):
            continue
        req = load(f"server/{tag}/requests.json")
        print(f"== {req['repo']}: first request {req['first_request_after_startup_seconds']:.1f} s, peak GPU0 memory.used {req['gpu0_memory_used_mib_peak']} MiB")
        for r in req["requests"]:
            print("   %-22s %-5s median %.2f s (%.2f..%.2f, n=%d) %8.1f MiB" % (r["kind"], r["clip"], r["seconds_median"], r["seconds_min"], r["seconds_max"], len(r["seconds"]), r["response_bytes"] / 2**20))
        for m in req["media"]:
            print("   media %-34s %dx%d %d frames %.2f fps %.2f s %s" % (m["file"], m["width"], m["height"], m["frames_decoded"], m["fps"], m["duration_seconds"], m["response_fields"]))
        print("   errors", [(e["case"], e["status"]) for e in req["errors"]], req["degenerate_max_res_2"])
        if os.path.exists(os.path.join(EVIDENCE, "server", tag, "comparison.json")):
            cmp = load(f"server/{tag}/comparison.json")
            for clip, e in cmp["clips"].items():
                d, s = e["default"], e["strided_raw"]
                print("   %s default: cameras %s" % (clip, d["cameras_vs_reference"]))
                print("      video vs reference rendering %s; motion %s" % (d["depth_video_vs_reference_rendering"], {k: round(v, 5) for k, v in d["camera_motion"].items()}))
                print("      strided raw: depth %s conf %s cameras %s" % (s["depth_vs_reference"], s["conf_vs_reference"], s["cameras_vs_reference"]))
                print("      vs reference bf16 %s fp32 %s" % (s["depth_vs_reference_bf16"], s["depth_vs_reference_fp32"]))


for name in sys.argv[1:] or ("parity", "perf", "capacity", "server"):
    globals()[name]()
