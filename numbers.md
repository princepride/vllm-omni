# Numbers for the pull request, with their files

Every table from "Environment" to "Tracker boxes" below is printed by
`python scripts/make_numbers.py` from the raw files of this bundle; the file
behind each table is named above it. All vLLM-Omni measurements are from one
run of `scripts/run_port_measurements.sh` on commit `6fd05d9ee`; the final
commit (`bcbfc9532`) differs from it in text only
(`checks/measured_to_final.diff`). Inputs: one
public clip (`inputs/park-two-people-dog.mp4`, 124 frames, 480x832, two
people) with the boxes and masks SAM 3 returned for it (211 person instances),
passed on unchanged.

Request names: `boxes_default` (boxes only, default intrinsics),
`masks_default` (boxes and masks, default intrinsics), `masks_intrinsics`
(boxes, masks and one intrinsics matrix per frame), `boxes_single_intrinsics`
(boxes only, one intrinsics matrix), `masks_intrinsics_vertices` (the third
with `return_vertices=true`), `still` (frame 40 as a PNG with its two people).

Figures that the documentation rounds or gives as a range, because they
differ between runs of the same scripts: timings (a few percent; a single-crop
forward 70 to 83 ms), parity maxima at the 0.001 mm level, the first request
after startup (2.6 to 2.8 s) and the startup warm-up (30, 19, 4 and 5 s in
four server starts, the first on a machine loaded by another job). This bundle holds
the last run only; the earlier runs' files were overwritten by it, so the
ranges themselves are not backed by files here.

## Environment

| Item | Value | File |
| --- | --- | --- |
| vLLM-Omni commit measured | `6fd05d9ee40ebe8c9f354967beecdb97d76271b8` | `logs/measured_commit.txt`, `meta.commit` of every JSON |
| Reference implementation | `facebookresearch/sam-3d-body@b5c765a0d89d789985e186d396315e7590887b94`, `inference_type="body"` | `performance/reference.json`, `reference/reference_run_meta.json` |
| Checkpoint | `jetjodh/sam-3d-body-dinov3` revision `1f026b2cc9076fd460243dae553cff9b0dcd199d` (ungated copy of `facebook/sam-3d-body-dinov3`) | `performance/port.json` |
| GPU, driver, memory | NVIDIA B300 SXM6 AC, 595.112.07, 275040 MiB | `performance/port.json` |
| PyTorch / CUDA | 2.14.0+cu130 / 13.0 | `performance/port.json` |
| Transformers | 5.22.2 | `performance/port.json` |
| vLLM | 0.34.0 | `performance/port.json` |
| Backbone precision | torch.bfloat16 (port), torch.bfloat16 (reference) | both performance files |

## Parity: server responses against the reference

Source: `parity/server_vs_reference.json` (from `server/*.json` and `reference/*.npz`). Maximum / mean absolute difference over all bodies.

| Request vs reference | Bodies | 3D keypoints (mm) | 2D keypoints (px) | Translation (mm) |
| --- | --- | --- | --- | --- |
| boxes_default vs reference | 211 | 0.0025 / 0.0001 | 0.0017 / 0.0001 | 0.0067 / 0.0004 |
| masks_default vs reference | 211 | 0.0195 / 0.0008 | 0.0134 / 0.0002 | 0.0312 / 0.0010 |
| masks_intrinsics vs reference | 211 | 0.0157 / 0.0008 | 0.0145 / 0.0002 | 0.0228 / 0.0008 |
| boxes_single_intrinsics vs reference | 211 | 0.0093 / 0.0001 | 0.0037 / 0.0001 | 0.0026 / 0.0003 |
| masks_intrinsics_vertices (JSON part) vs reference | 211 | 0.0158 / 0.0008 | 0.0144 / 0.0002 | 0.0226 / 0.0008 |
| still image vs reference on the same image | 2 | 0.0003 / 0.0001 | 0.0001 / 0.0000 | 0.0008 / 0.0002 |

| Meshes (`return_vertices=true`, 211 bodies) | Value |
| --- | --- |
| npz_entries | {"vertices": [[211, 18439, 3], "float16"], "faces": [[36874, 3], "int32"], "frame_index": [[211], "int32"], "id": [[211], "int32"]} |
| api float16 vertices vs reference float32 vertices (mm) | {"max": 0.4906654357910156, "mean": 0.0765405878933275} |
| float16 rounding alone: reference rounded to float16 vs reference (mm) | {"max": 0.48828125, "mean": 0.07651096051364958} |
| api float16 vertices vs reference rounded to float16 | {"values": 11671887, "differing_values": 204900, "max_mm": 0.9765625} |
| vertices_abs_max_m | 1.7737317085266113 |

Other checks in the same file:

| Check | Value |
| --- | --- |
| Two concurrent requests vs the same requests in sequence, 3 repetitions, largest 3D keypoint difference | 0.0012 mm |
| Still image (PNG of frame 40) vs frame 40 of the video request, 3D keypoints | 0.0026 mm |
| Still image response `width`, `height`, `num_frames`, `fps` | {"width": 480, "height": 832, "num_frames": 1, "fps": 25.0} |
| Reprojection of `keypoints_3d + camera_translation` with the request's K vs `keypoints_2d` | 2.08e-04 px |
| Degenerate boxes (one-pixel box, box collapsing in float32) | (0, 0): finite=True; (0, 1): finite=True |

## Attribution

Source: `parity/attribution.json`. 211 bodies; maximum / mean against the reference outputs.

| Run | 3D keypoints (mm) | 2D keypoints (px) | Translation (mm) |
| --- | --- | --- | --- |
| boxes_default: production pipeline (BF16, default kernels) vs reference | 0.0029 / 0.0001 | 0.0020 / 0.0001 | 0.0048 / 0.0004 |
| boxes_default: network under vLLM's attention setting (BF16) vs reference | 11.1330 / 0.2552 | 6.5281 / 0.0748 | 16.8076 / 0.5709 |
| masks_default: production pipeline (BF16, default kernels) vs reference | 0.0196 / 0.0008 | 0.0134 / 0.0002 | 0.0310 / 0.0011 |
| masks_default: network under vLLM's attention setting (BF16) vs reference | 11.1804 / 0.2378 | 5.7062 / 0.0628 | 14.8182 / 0.5209 |
| boxes_default: pipeline with FP32 backbone vs BF16 reference | 32.6608 / 0.3800 | 12.4171 / 0.1243 | 17.9238 / 0.8446 |
| masks_default: pipeline with FP32 backbone vs BF16 reference | 12.0651 / 0.3578 | 6.1462 / 0.0975 | 22.2378 / 0.7935 |

| Backbone: Transformers DINOv3 vs reference torch.hub DINOv3 (BF16) | Crops | Feature values | Differing values |
| --- | --- | --- | --- |
| pytorch_default_kernels | 211 | 276,561,920 | 0 |
| vllm_process_setting | 211 | 276,561,920 | 0 |

## Batch invariance

Source: `parity/batch_invariance.json`. Largest difference over 211 bodies.

| Request | Comparison | 3D keypoints (mm) | Translation (mm) | 2D keypoints (px) |
| --- | --- | --- | --- | --- |
| boxes_default | production estimate (chunks of 64) vs single crops | 0.0028 | 0.0057 | 0.0018 |
| boxes_default | same request repeated | 0.0009 | 0.0048 | 0.0007 |
| boxes_default | chunks of 8 vs single crops | 0.0035 | 0.0055 | 0.0028 |
| boxes_default | chunks of 128 vs single crops | 0.0014 | 0.0057 | 0.0010 |
| masks_default | production estimate (chunks of 64) vs single crops | 0.0193 | 0.0312 | 0.0132 |
| masks_default | same request repeated | 0.0008 | 0.0029 | 0.0009 |
| masks_default | chunks of 8 vs single crops | 0.0023 | 0.0029 | 0.0010 |
| masks_default | chunks of 128 vs single crops | 0.0033 | 0.0043 | 0.0016 |

With masks, per forward of the production run: crops 0-63: 0.0052 mm, crops 64-127: 0.0043 mm, crops 128-191: 0.0193 mm, crops 192-210: 0.0022 mm.

### Mask encoder across batch sizes

Source: `parity/mask_residual.json`. Output of each layer of the mask encoder for the 211 mask crops, in a batch vs one crop at a time.

| Convolutions | Comparison | First differing layer | Max abs difference of the mask embedding | Differing values |
| --- | --- | --- | --- | --- |
| cudnn_enabled | batch 8 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_enabled | batch 19 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_enabled | batch 60 vs 1 | 6:Conv2d | 8.99e-05 | 235,912,416 of 276,561,920 |
| cudnn_enabled | batch 64 vs 1 | 6:Conv2d | 8.99e-05 | 251,640,356 of 276,561,920 |
| cudnn_enabled | batch 128 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_disabled | batch 8 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_disabled | batch 19 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_disabled | batch 60 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_disabled | batch 64 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |
| cudnn_disabled | batch 128 vs 1 | none | 0.00e+00 | 0 of 276,561,920 |

## Performance: this port against the reference

Sources: `performance/reference.json`, `performance/port.json` (raw per-call records under `records`). Same 211 crops with masks, BF16, warm, 5 repetitions, `torch.cuda.synchronize()` around every timed call. Per body: median (min to max) over repetitions.

| Implementation and scope | Batching | Calls per repetition | ms per body | ms per call | Peak allocated (GiB) |
| --- | --- | --- | --- | --- | --- |
| Reference, network (`forward_step`) | people of one frame (1 or 2) | 113 | 73.25 (73.04 to 73.39) | 136.0 (130.2 to 253.6) | 4.69 |
| Reference, end to end (`process_one_image`) | people of one frame (1 or 2) | 113 | 126.27 (126.10 to 137.06) | 238.3 (190.7 to 599.7) | 3.45 |
| Port, network (`_run_network`) | 1 | 211 | 80.03 (79.70 to 80.61) | 79.8 (76.9 to 159.7) | 2.61 |
| Port, network (`_run_network`) | people of one frame (1 or 2) | 113 | 43.56 (42.84 to 43.83) | 80.5 (76.9 to 146.6) | 2.61 |
| Port, network (`_run_network`) | 64 (production) | 4 | 7.10 (7.06 to 7.18) | 440.9 (169.9 to 449.6) | 5.98 |
| Port, end to end (`estimate`, whole clip) | 64 (production) | 1 | 7.48 (7.41 to 7.72) | 1578.3 (1563.8 to 1628.3) | 5.98 |

Allocated after load: reference 3.30 GiB, port 2.46 GiB. The reference's network peak includes 1.27 GiB of prepared input batches held on the GPU by the measurement; its end-to-end peak does not.

## Capacity: one forward against the number of crops

BF16 backbone (default). Source: `capacity/forward_capacity.json`. Allocated after load: 2.46 GiB. Median (min to max) of 5 forwards.

| Crops | ms per forward | ms per body | Peak allocated (GiB) | Reserved (GiB) |
| --- | --- | --- | --- | --- |
| 1 | 82.2 (73.8 to 82.6) | 82.18 | 2.61 | 4.25 |
| 2 | 83.4 (81.3 to 85.1) | 41.68 | 2.61 | 4.25 |
| 4 | 88.1 (86.9 to 89.6) | 22.02 | 2.71 | 4.29 |
| 8 | 105.9 (104.8 to 106.3) | 13.23 | 2.93 | 4.65 |
| 16 | 150.8 (147.7 to 151.1) | 9.42 | 3.36 | 5.76 |
| 32 | 241.3 (237.7 to 242.1) | 7.54 | 4.23 | 7.80 |
| 64 | 443.2 (438.8 to 450.5) | 6.92 | 5.98 | 11.88 |
| 128 | 838.4 (836.7 to 842.1) | 6.55 | 9.46 | 20.04 |
| 256 | 1709.2 (1682.7 to 1759.0) | 6.68 | 16.42 | 36.36 |

FP32 backbone (`--dtype float32`). Source: `capacity/forward_capacity_float32.json`. Allocated after load: 4.09 GiB. Median (min to max) of 5 forwards.

| Crops | ms per forward | ms per body | Peak allocated (GiB) | Reserved (GiB) |
| --- | --- | --- | --- | --- |
| 1 | 119.7 (116.9 to 120.6) | 119.74 | 4.24 | 4.41 |
| 2 | 154.1 (153.0 to 156.7) | 77.06 | 4.30 | 4.45 |
| 4 | 229.1 (227.8 to 229.5) | 57.27 | 4.47 | 4.63 |
| 8 | 369.8 (368.3 to 370.6) | 46.22 | 4.82 | 5.43 |
| 16 | 680.9 (679.6 to 687.3) | 42.55 | 5.52 | 6.69 |
| 32 | 1241.9 (1239.6 to 1244.6) | 38.81 | 6.92 | 9.21 |
| 64 | 2415.8 (2413.2 to 2435.5) | 37.75 | 9.71 | 14.23 |
| 128 | 4754.5 (4752.4 to 4762.1) | 37.14 | 15.30 | 24.28 |
| 256 | 9436.8 (9432.5 to 9444.0) | 36.86 | 26.47 | 44.38 |

## Server

Sources: `server/timings.tsv` (curl `time_total`, every repetition), `server/gpu_memory.log`, `server/startup.txt`, `server/serve.log`.

| Request | Repetitions | HTTP | Seconds, median (min to max) | Response bytes |
| --- | --- | --- | --- | --- |
| first_request_after_startup | 1 | 200 | 2.734 (2.734 to 2.734) | 1,600,663 |
| boxes_default | 5 | 200 | 1.861 (1.842 to 1.888) | 1,600,985 |
| masks_default | 5 | 200 | 1.960 (1.916 to 1.975) | 1,600,677 |
| masks_intrinsics | 5 | 200 | 1.928 (1.914 to 1.970) | 1,601,692 |
| boxes_single_intrinsics | 5 | 200 | 1.881 (1.858 to 1.891) | 1,601,439 |
| masks_intrinsics_vertices | 5 | 200 | 2.614 (2.577 to 2.665) | 27,674,687 |
| still | 5 | 200 | 0.120 (0.117 to 0.212) | 17,459 |
| concurrent_boxes_single_intrinsics_0 | 1 | 200 | 1.964 (1.964 to 1.964) | 1,601,107 |
| concurrent_masks_default_0 | 1 | 200 | 3.794 (3.794 to 3.794) | 1,600,692 |
| concurrent_boxes_single_intrinsics_1 | 1 | 200 | 1.945 (1.945 to 1.945) | 1,601,566 |
| concurrent_masks_default_1 | 1 | 200 | 3.753 (3.753 to 3.753) | 1,601,046 |
| concurrent_boxes_single_intrinsics_2 | 1 | 200 | 1.967 (1.967 to 1.967) | 1,601,614 |
| concurrent_masks_default_2 | 1 | 200 | 3.785 (3.785 to 3.785) | 1,600,708 |
| degenerate_boxes | 1 | 200 | 0.146 (0.146 to 0.146) | 17,504 |

```
server ready after 139 s
after startup (weights loaded, warm-up done): 10162 MiB
after the requests above: 10234 MiB
```

Invalid requests (`server/errors.txt`):

```
no_frames -> 400 {"error":{"message":"Provide 'frames': the people to reconstruct, as JSON.","type":"Bad Request","param":null,"code":400}}
frame_out_of_range -> 400 {"error":{"message":"SAM 3D Body frame_index 124 is outside the 124-frame video","type":"Bad Request","param":null,"code":400}}
mask_size_mismatch -> 400 {"error":{"message":"SAM 3D Body frame 0: mask size [2, 2] does not match the 480x832 video (expected [832, 480])","type":"Bad Request","param":null,"code":400}}
not_a_video -> 400 {"error":{"message":"SAM 3D Body input has no video stream","type":"Bad Request","param":null,"code":400}}
id_beyond_int32 -> 400 {"error":{"message":"SAM 3D Body frame 0: id 4294967296 does not fit in 32 bits","type":"Bad Request","param":null,"code":400}}
huge_box -> 400 {"error":{"message":"SAM 3D Body frame 0: box [0, 0, 1e+30, 1e+30] has a coordinate beyond 1e+06 pixels","type":"Bad Request","param":null,"code":400}}
infinite_focal -> 400 {"error":{"message":"SAM 3D Body intrinsics must be a pinhole matrix [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] without skew, with focal lengths from 1 to 1e+07 pixels and a principal point within 1e+07 pixels, got [[1e+300, 0, 240], [0, 1e+300, 416], [0, 0, 1]]","type":"Bad Request","param":null,"code":400}}
colliding_intrinsics -> 400 {"error":{"message":"SAM 3D Body intrinsics list frame 0 more than once","type":"Bad Request","param":null,"code":400}}
```

## Statistics behind the documentation's caveats

Source: `parity/server_stats.json` (from the server's responses).

| Focal length: default vs estimated, boxes only, 211 bodies | Value |
| --- | --- |
| Focal lengths (px) | 960.5 and 629.4, ratio 1.526 |
| Distance ratio divided by focal ratio, mean (min to max) | 0.977 (0.933 to 0.986) |
| Root-relative body keypoints, mean distance per body (mm): mean, median, max | 32.4, 31.7, 124.6 |
| 2D body keypoints, mean distance per body (px): mean, median, max | 1.98, 0.48, 64.71 |

| Request | Person | Frames | Triples | Median (mm) | 95th percentile (mm) | Max (mm) |
| --- | --- | --- | --- | --- | --- | --- |
| masks_intrinsics | id 0 | all | 111 | 18.5 | 78.3 | 481.9 |
| masks_intrinsics | id 0 | box inside the frame (worst frame 3) | 80 | 20.0 | 77.9 | 101.9 |
| masks_intrinsics | id 0 | box touching the frame border (worst frame 111) | 31 | 16.5 | 57.8 | 481.9 |
| masks_intrinsics | id 1 | all | 96 | 8.5 | 32.2 | 1198.1 |
| masks_intrinsics | id 1 | box inside the frame (worst frame 31) | 59 | 7.2 | 23.7 | 29.8 |
| masks_intrinsics | id 1 | box touching the frame border (worst frame 95) | 37 | 9.0 | 88.0 | 1198.1 |
| boxes_single_intrinsics | id 0 | all | 111 | 19.4 | 85.0 | 366.5 |
| boxes_single_intrinsics | id 0 | box inside the frame (worst frame 3) | 80 | 19.8 | 83.8 | 100.4 |
| boxes_single_intrinsics | id 0 | box touching the frame border (worst frame 111) | 31 | 18.6 | 74.0 | 366.5 |
| boxes_single_intrinsics | id 1 | all | 96 | 9.1 | 32.6 | 1154.5 |
| boxes_single_intrinsics | id 1 | box inside the frame (worst frame 31) | 59 | 7.2 | 23.9 | 30.5 |
| boxes_single_intrinsics | id 1 | box touching the frame border (worst frame 95) | 37 | 10.0 | 53.2 | 1154.5 |

## Event loop

Source: `capacity/event_loop_stall.json`. Work done in a worker thread; the stall is the longest gap between wake-ups of a 5 ms ticker on the event loop.

| Step | Instances or bodies | JSON (MiB) | Seconds | Longest stall (s) |
| --- | --- | --- | --- | --- |
| decode+validate frames | 4096 | 6.9 | 0.25 to 0.26 | 0.077 to 0.092 |
| decode+validate frames | 4096 | 16.9 | 0.63 to 1.15 | 0.201 to 0.535 |
| decode+validate frames | 4096 | 36.1 | 1.31 to 1.33 | 0.422 to 0.429 |
| render response | 211 | 1.6 | 0.11 to 0.13 | 0.014 to 0.048 |
| render response | 4096 | 30.1 | 3.49 to 3.63 | 0.612 to 0.733 |

## Offline `Omni.generate`

Source: `server/offline_generate.json`, `logs/offline_generate.log`.

| Video given as | Seconds | 3D keypoints, largest difference |
| --- | --- | --- |
| file path (masks, meshes) | 2.79 | 0.0196 mm vs the reference |
| uint8 array [T, H, W, 3] | 1.72 | 0.0010 mm vs the file-path call; fps None |
| list of uint8 arrays [H, W, 3] | 1.70 | 0.0008 mm vs the file-path call; fps None |

## Tracker boxes stretched by stray mask pixels

Source: `parity/stretched_boxes.json` (per-instance rows under `per_stretched_instance`). 39 of 211 SAM 3 boxes overlap the box of their mask's largest connected component by less than 0.9 IoU; 11 by less than 0.5. 206 of 211 boxes are exactly the box of the whole mask. The request was repeated with the stretched boxes replaced by the main-component boxes (`inputs/frames_main_component_boxes.json`).

| Request | Hip midpoint moved on the 39 stretched instances (mm): median / p95 / max | Largest move on the other 172 (mm) | Deviation from neighbouring frames, given boxes (mm): median / p95 / max | The same with main-component boxes |
| --- | --- | --- | --- | --- |
| masks_intrinsics | 12.6 / 49.9 / 60.2 | 0.0025 | 9.7 / 39.6 / 84.2 | 11.5 / 36.3 / 56.8 |
| boxes_default | 25.4 / 83.0 / 94.3 | 0.0041 | 16.2 / 56.1 / 180.0 | 17.0 / 51.6 / 121.3 |

## Figures in the documentation against this run

The API page (`docs/serving/video_bodies_api.md`) and the recipe
(`recipes/facebook/SAM-3D-Body-B300.md`) of the final commit quote the
figures below; the second column is this bundle's run and the third the
repeat on the final code (`repeat_on_final_code/`), where it covers the
figure. Timings were taken on a GPU node that other jobs were using.

| Documentation says | This run | Repeat |
| --- | --- | --- |
| Request times 1.9 s (boxes only), 2.0 s (boxes and masks), 2.6 s (meshes), 0.12 s (still image) | 1.86 s, 1.96 s, 2.61 s, 0.12 s | 1.87 s, 1.92 s, 2.62 s, 0.12 s |
| About 7 ms per body in full batches; a single-crop forward about 80 ms | 6.92 ms; 82.2 ms | |
| Two concurrent requests: one after about 2 s, the other after about 3.8 s | 1.94 to 1.97 s; 3.75 to 3.79 s | 1.95 to 2.05 s; 3.79 to 3.87 s |
| Warm-up 5 s of a startup of 139 s in the measured run | 5 s of 139 s | startup 104 s |
| First request after startup about 2.7 s instead of 1.9 s | 2.73 s | 3.15 s |
| Weights and rig 2.5 GiB, 64-crop forward peaks at 6.0 GiB (9.5 GiB for 128), server process 10 GiB | 2.46 GiB, 5.98 GiB, 9.46 GiB; after startup (weights loaded, warm-up done): 10162 MiB; after the requests above: 10234 MiB | |
| Other requests delayed by about 0.1 s (4096 instances, 7 MiB), about half a second for a `frames` part at the size limit, 0.6 to 0.7 s while 4096 bodies are rendered | 0.09 s; 0.43 s at 36 MiB (the limit is 32 MiB; one repetition at 17 MiB stalled 0.53 s); 0.61 to 0.73 s | |
| Recipe: one forward about 80 ms (1 crop), 105 ms (8), 245 ms (32), 445 ms (64), 840 ms (128) | 82, 106, 241, 443, 838 ms | |
| Recipe: reference 73 ms network and 126 ms end to end per body; port 80 ms (batch 1), 44 ms (per frame), 7 ms (64), 7.5 ms end to end | 73.3 and 126.3 ms; 80.0, 43.6, 7.10, 7.48 ms | |
| Recipe: differences from the reference below 0.02 mm and 0.01 px with boxes only, below 0.05 mm and 0.02 px with masks; two runs differ by up to 0.001 mm | parity table above; 0.0009 mm | 0.0094 mm and 0.0039 px with boxes only, 0.0196 mm and 0.0142 px with masks; 0.0007 mm |
| Recipe: batch invariance below 0.01 mm, 0.02 mm with masks at 64; concurrent requests to less than 0.01 mm | 0.0028 mm, 0.0193 mm; 0.0012 mm | 0.0029 mm, 0.0194 mm; 0.0053 mm |
| Recipe: vLLM's attention setting 0.25 mm on average, up to 11 mm (17 mm translation); FP32 0.4 mm on average, up to 33 mm (22 mm), 64 crops in 2.4 s instead of 0.45 s | 0.24 to 0.26 mm, 11.2 mm (16.8 mm); 0.36 to 0.38 mm, 32.7 mm; 2.42 s and 0.44 s | |
| Stretched boxes: 39 of 211, 11 beyond twice the area; bodies up to 6 cm apart (9 cm without masks); recipe: 13 mm median and 60 mm at most (25 mm and 94 mm without masks) | 12.6 and 60.2 mm; 25.4 and 94.3 mm | |
| Jitter of fully visible people: 7 and 20 mm median, up to 30 and 102 mm; up to 1.2 m while leaving the frame | 7.2 and 20.0 mm; 29.8 and 101.9 mm; 1198 mm | |
| Focal length: 629 px instead of 960 px, distance 0.93 to 0.99 times that ratio, keypoints 32 mm apart on average | see "Statistics behind the documentation's caveats" | |
| Float16 moves a vertex coordinate by at most 0.5 mm (0.08 mm on average) | 0.488 mm, 0.077 mm | |

Not backed by a file in this bundle: the general statements that a box much
larger than the person or covering two people degrades the result, that a
child or a very tall person is placed too far or too near, and that truncated
bodies are completed by guesswork. `PIL` frames for `Omni.generate` are
covered by a unit test only.

## Checks on the final commit

| Check | Result | File |
| --- | --- | --- |
| Comments added by `git diff 7680212cd...HEAD` outside Markdown (license headers and tool directives exempt) | `0 added comment line(s) in 28 non-Markdown file(s)` | `checks/added_comments.txt` |
| Classes and functions of the new files without a docstring | `0 of 183 classes and functions (plus modules) lack a docstring` | `checks/docstrings.txt` |
| `pytest tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py tests/entrypoints/openai_api/test_api_server_guards.py tests/model_tests/diffusion/test_alignment.py tests/diffusion/test_diffusion_output_formatter.py tests/diffusion/models/video_depth_anything tests/entrypoints/openai_api/test_video_server.py` | 640 passed, 4 skipped, 22 warnings in 176.27s (0:02:56) | `checks/pytest_final_commit.txt` |
| `pre-commit run --from-ref origin/main --to-ref HEAD` | 14 hooks pass; `mypy-3.10` reports 6 errors, all on lines the commit does not touch (`model_metadata.py:55`, `output_formatter.py:66,156,179,391,401`); the hook is skipped in CI | `checks/pre_commit.txt`, `checks/mypy_preexisting.txt` |
| `mkdocs build --strict` in a clone of the branch | Documentation built in 173.30 seconds; exit 0 | `checks/mkdocs_build_strict.log` |

On the measured commit (`6fd05d9ee`):

| Check | Result | File |
| --- | --- | --- |
| `pytest tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py` | 91 passed, 39 warnings in 102.32s (0:01:42) | `checks/pytest_new_tests.txt` |
| Wider set: the above plus `tests/entrypoints/openai_api/test_api_server_guards.py tests/model_tests/diffusion/test_alignment.py tests/diffusion/test_diffusion_output_formatter.py tests/diffusion/lora tests/diffusion/model_loader/test_diffusers_loader.py tests/diffusion/test_diffusion_output_metadata.py tests/diffusion/models/video_depth_anything tests/entrypoints/openai_api/test_video_server.py tests/entrypoints/test_utils.py tests/diffusion/test_mossimage_registry.py tests/diffusion/models/qwen_image_21/test_registry.py` | 1138 passed, 4 skipped, 43 warnings, 2 errors in 879.24s (0:14:39) | `checks/pytest_wider_set.txt` |

Tests of the wider set that did not pass: ERROR tests/diffusion/lora/test_diffusion_lora.py::test_diffusion_model[omni_runner0]; ERROR tests/diffusion/lora/test_images_generations_lora.py::test_images_generations_per_request_lora_switching[zimage_turbo_lora].

Both are real-model LoRA end-to-end tests whose engine start-up fails on this machine while Triton compiles its CUDA helper with `gcc` and `Python.h` is missing (`checks/pytest_wider_set.txt`); they do not load code this change touches. In an earlier run of the same set, `tests/diffusion/lora/test_merged_trainer_engine.py::test_trainer_multi_rank_failures_before_and_after_gather_do_not_deadlock[export_fail_rank1]` failed once with `EADDRINUSE` on the random port it picks while another job was using the node; it passed alone and in this run.
