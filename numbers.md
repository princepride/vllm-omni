# Numbers for the pull request, with their files

Every table from "Environment" to "Provenance" below is printed by
`python scripts/make_numbers.py` from the raw files of this bundle; the file
behind each table is named above it. `python scripts/make_numbers_md.py`
writes this file. All vLLM-Omni measurements are from one run of
`scripts/run_port_measurements.sh` on commit `d22f52051`
(`logs/measured_commit.txt`); the final commit (`checks/final_commit.txt`)
differs from it in text, one test and one non-numeric code change
(`checks/measured_to_final.diff`, README). Inputs: one public clip
(`inputs/park-two-people-dog.mp4`, 124 frames, 480x832, two people) with the
boxes and masks SAM 3 returned for it (211 person instances), passed on
unchanged.

Request names: `boxes_default` (boxes only, default intrinsics),
`masks_default` (boxes and masks, default intrinsics), `masks_intrinsics`
(boxes, masks and one intrinsics matrix per frame), `boxes_single_intrinsics`
(boxes only, one intrinsics matrix), `masks_intrinsics_vertices` (the third
with `return_vertices=true`), `still` (frame 40 as a PNG with its two people).

## Environment

| Item | Value | File |
| --- | --- | --- |
| vLLM-Omni commit measured | `d22f52051b80312e74becef3bead3cfbafebd620` | `logs/measured_commit.txt`, `meta.commit` of the JSON files that carry one |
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
| boxes_default vs reference | 211 | 0.0021 / 0.0001 | 0.0019 / 0.0001 | 0.0047 / 0.0004 |
| masks_default vs reference | 211 | 0.0196 / 0.0008 | 0.0134 / 0.0002 | 0.0310 / 0.0010 |
| masks_intrinsics vs reference | 211 | 0.0157 / 0.0008 | 0.0144 / 0.0002 | 0.0227 / 0.0008 |
| boxes_single_intrinsics vs reference | 211 | 0.0107 / 0.0001 | 0.0044 / 0.0001 | 0.0026 / 0.0003 |
| masks_intrinsics_vertices (JSON part) vs reference | 211 | 0.0159 / 0.0008 | 0.0144 / 0.0002 | 0.0228 / 0.0008 |
| still image vs reference on the same image | 2 | 0.0004 / 0.0001 | 0.0001 / 0.0000 | 0.0008 / 0.0003 |

| Meshes (`return_vertices=true`, 211 bodies) | Value |
| --- | --- |
| npz_entries | {"vertices": [[211, 18439, 3], "float16"], "faces": [[36874, 3], "int32"], "frame_index": [[211], "int32"], "id": [[211], "int32"]} |
| api float16 vertices vs reference float32 vertices (mm) | {"max": 0.4906654357910156, "mean": 0.07654042669875946} |
| float16 rounding alone: reference rounded to float16 vs reference (mm) | {"max": 0.48828125, "mean": 0.07651096051364958} |
| api float16 vertices vs reference rounded to float16 | {"values": 11671887, "differing_values": 202818, "max_mm": 0.9765625} |
| vertices_abs_max_m | 1.7737317085266113 |

Other checks in the same file:

| Check | Value |
| --- | --- |
| Two concurrent requests vs the same requests in sequence, 3 repetitions, largest 3D keypoint difference | 0.0023 mm |
| Still image (PNG of frame 40) vs frame 40 of the video request, 3D keypoints | 0.0027 mm |
| Still image response `width`, `height`, `num_frames`, `fps` | {"width": 480, "height": 832, "num_frames": 1, "fps": 25.0} |
| Reprojection of `keypoints_3d + camera_translation` with the request's K vs `keypoints_2d` | 2.00e-04 px |
| Degenerate boxes (one-pixel box, box collapsing in float32) | (0, 0): finite=True; (0, 1): finite=True |

## Attribution

Source: `parity/attribution.json`. 211 bodies; maximum / mean against the reference outputs.

| Run | 3D keypoints (mm) | 2D keypoints (px) | Translation (mm) |
| --- | --- | --- | --- |
| boxes_default: production pipeline (BF16, default kernels) vs reference | 0.0024 / 0.0001 | 0.0017 / 0.0001 | 0.0067 / 0.0004 |
| boxes_default: network under vLLM's attention setting (BF16) vs reference | 11.1332 / 0.2552 | 6.5282 / 0.0748 | 16.8080 / 0.5709 |
| masks_default: production pipeline (BF16, default kernels) vs reference | 0.0196 / 0.0008 | 0.0134 / 0.0002 | 0.0312 / 0.0010 |
| masks_default: network under vLLM's attention setting (BF16) vs reference | 11.1803 / 0.2378 | 5.7059 / 0.0628 | 14.8201 / 0.5209 |
| boxes_default: pipeline with FP32 backbone vs BF16 reference | 32.6604 / 0.3800 | 12.4167 / 0.1243 | 17.9229 / 0.8447 |
| masks_default: pipeline with FP32 backbone vs BF16 reference | 12.0652 / 0.3578 | 6.1465 / 0.0975 | 22.2373 / 0.7935 |

| Backbone: Transformers DINOv3 vs reference torch.hub DINOv3 (BF16) | Crops | Feature values | Differing values |
| --- | --- | --- | --- |
| pytorch_default_kernels | 211 | 276,561,920 | 0 |
| vllm_process_setting | 211 | 276,561,920 | 0 |

## Batch invariance

Source: `parity/batch_invariance.json`. Largest difference over 211 bodies.

| Request | Comparison | 3D keypoints (mm) | Translation (mm) | 2D keypoints (px) |
| --- | --- | --- | --- | --- |
| boxes_default | production estimate (chunks of 64) vs single crops | 0.0023 | 0.0067 | 0.0017 |
| boxes_default | same request repeated | 0.0007 | 0.0029 | 0.0006 |
| boxes_default | chunks of 8 vs single crops | 0.0032 | 0.0064 | 0.0027 |
| boxes_default | chunks of 128 vs single crops | 0.0018 | 0.0057 | 0.0012 |
| masks_default | production estimate (chunks of 64) vs single crops | 0.0194 | 0.0310 | 0.0132 |
| masks_default | same request repeated | 0.0007 | 0.0029 | 0.0006 |
| masks_default | chunks of 8 vs single crops | 0.0020 | 0.0019 | 0.0010 |
| masks_default | chunks of 128 vs single crops | 0.0032 | 0.0057 | 0.0017 |

With masks, per forward of the production run: crops 0-63: 0.0052 mm, crops 64-127: 0.0045 mm, crops 128-191: 0.0194 mm, crops 192-210: 0.0021 mm.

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
| Port, network (`_run_network`) | 1 | 211 | 89.77 (79.97 to 95.92) | 80.1 (77.0 to 186.9) | 2.61 |
| Port, network (`_run_network`) | people of one frame (1 or 2) | 113 | 46.52 (45.67 to 49.73) | 81.8 (75.2 to 175.0) | 2.61 |
| Port, network (`_run_network`) | 64 (production) | 4 | 7.06 (7.03 to 7.13) | 438.7 (168.9 to 449.7) | 5.98 |
| Port, end to end (`estimate`, whole clip) | 64 (production) | 1 | 8.00 (7.53 to 8.61) | 1687.7 (1589.3 to 1817.0) | 5.98 |

Allocated after load: reference 3.30 GiB, port 2.46 GiB. The reference's network peak includes 1.27 GiB of prepared input batches held on the GPU by the measurement; its end-to-end peak does not.

## Performance, back-to-back pair

Sources: `performance/same_session/reference.json`, `performance/same_session/port.json`, logs and `node_load.txt` (load average 10 to 15 on 24 cores) in the same directory. Made by an independent reviewer on code equal to the measured commit's, reference first and port right after, on GPU 1; same 211 crops with masks, BF16, warm, 5 repetitions. Median per body (per call).

| Implementation and scope | Batching | ms per body | ms per call |
| --- | --- | --- | --- |
| Reference, network | people of one frame (1 or 2) | 71.57 | 132.4 |
| Reference, end to end (`process_one_image`) | people of one frame (1 or 2) | 129.70 | 237.4 |
| Port, network | 1 | 79.71 | 79.7 |
| Port, network | people of one frame (1 or 2) | 44.54 | 81.7 |
| Port, network | 64 (production) | 7.38 | 458.1 |
| Port, end to end (`estimate`, whole clip) | 64 (production) | 7.80 | 1645.4 |

## Capacity: one forward against the number of crops

BF16 backbone (default). Source: `capacity/forward_capacity.json`. Allocated after load: 2.46 GiB. Median (min to max) of 5 forwards.

| Crops | ms per forward | ms per body | Peak allocated (GiB) | Reserved (GiB) |
| --- | --- | --- | --- | --- |
| 1 | 70.9 (70.4 to 73.5) | 70.94 | 2.61 | 4.25 |
| 2 | 81.8 (73.4 to 84.7) | 40.90 | 2.61 | 4.25 |
| 4 | 88.3 (87.8 to 90.5) | 22.06 | 2.71 | 4.29 |
| 8 | 106.8 (105.2 to 109.3) | 13.35 | 2.93 | 4.65 |
| 16 | 149.7 (147.0 to 150.7) | 9.36 | 3.36 | 5.76 |
| 32 | 240.1 (239.1 to 241.3) | 7.50 | 4.23 | 7.80 |
| 64 | 440.9 (436.2 to 443.8) | 6.89 | 5.98 | 11.88 |
| 128 | 840.2 (838.9 to 879.8) | 6.56 | 9.46 | 20.04 |
| 256 | 1676.9 (1671.9 to 1679.9) | 6.55 | 16.42 | 36.36 |

FP32 backbone (`--dtype float32`). Source: `capacity/forward_capacity_float32.json`. Allocated after load: 4.09 GiB. Median (min to max) of 5 forwards.

| Crops | ms per forward | ms per body | Peak allocated (GiB) | Reserved (GiB) |
| --- | --- | --- | --- | --- |
| 1 | 125.9 (119.9 to 129.5) | 125.92 | 4.24 | 4.41 |
| 2 | 155.4 (152.7 to 157.1) | 77.72 | 4.30 | 4.45 |
| 4 | 229.8 (229.8 to 230.1) | 57.46 | 4.47 | 4.63 |
| 8 | 370.6 (369.3 to 370.9) | 46.32 | 4.82 | 5.43 |
| 16 | 680.0 (678.9 to 685.8) | 42.50 | 5.52 | 6.69 |
| 32 | 1243.5 (1240.6 to 1250.3) | 38.86 | 6.92 | 9.21 |
| 64 | 2423.0 (2420.2 to 2461.5) | 37.86 | 9.71 | 14.23 |
| 128 | 4792.2 (4759.7 to 4816.1) | 37.44 | 15.30 | 24.28 |
| 256 | 9457.0 (9439.6 to 9542.0) | 36.94 | 26.47 | 44.38 |

## Server

Sources: `server/timings.tsv` (curl `time_total`, every repetition), `server/gpu_memory.log`, `server/startup.txt`, `server/serve.log`.

| Request | Repetitions | HTTP | Seconds, median (min to max) | Response bytes |
| --- | --- | --- | --- | --- |
| first_request_after_startup | 1 | 200 | 2.701 (2.701 to 2.701) | 1,600,872 |
| boxes_default | 5 | 200 | 1.901 (1.869 to 1.909) | 1,600,997 |
| masks_default | 5 | 200 | 1.956 (1.929 to 2.036) | 1,601,178 |
| masks_intrinsics | 5 | 200 | 1.986 (1.963 to 2.021) | 1,602,005 |
| boxes_single_intrinsics | 5 | 200 | 1.888 (1.848 to 1.951) | 1,601,645 |
| masks_intrinsics_vertices | 5 | 200 | 2.667 (2.608 to 2.679) | 27,674,421 |
| still | 5 | 200 | 0.122 (0.118 to 0.244) | 17,459 |
| concurrent_boxes_single_intrinsics_0 | 1 | 200 | 2.013 (2.013 to 2.013) | 1,601,454 |
| concurrent_masks_default_0 | 1 | 200 | 3.833 (3.833 to 3.833) | 1,601,036 |
| concurrent_boxes_single_intrinsics_1 | 1 | 200 | 2.041 (2.041 to 2.041) | 1,601,798 |
| concurrent_masks_default_1 | 1 | 200 | 3.871 (3.871 to 3.871) | 1,600,769 |
| concurrent_boxes_single_intrinsics_2 | 1 | 200 | 2.009 (2.009 to 2.009) | 1,601,580 |
| concurrent_masks_default_2 | 1 | 200 | 3.840 (3.840 to 3.840) | 1,600,898 |
| degenerate_boxes | 1 | 200 | 0.148 (0.148 to 0.148) | 17,520 |

```
server ready after 153 s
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
| masks_intrinsics | id 0 | all | 111 | 18.5 | 78.4 | 481.9 |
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
| decode+validate frames | 4096 | 6.9 | 0.25 to 0.31 | 0.081 to 0.106 |
| decode+validate frames | 4096 | 16.9 | 0.63 to 1.18 | 0.195 to 0.563 |
| decode+validate frames | 4096 | 36.1 | 1.33 to 1.35 | 0.426 to 0.444 |
| render response | 211 | 1.6 | 0.11 to 0.12 | 0.014 to 0.014 |
| render response | 4096 | 30.1 | 3.55 to 3.73 | 0.706 to 0.726 |

## Offline `Omni.generate`

Source: `server/offline_generate.json`, `logs/offline_generate.log`; the returned payloads are `offline/video_as_file_path.npz` (with meshes), `offline/video_as_array.npz` and `offline/video_as_list_of_frames.npz`.

| Video given as | Seconds | 3D keypoints, largest difference |
| --- | --- | --- |
| file path (masks, meshes) | 3.69 | 0.0196 mm vs the reference |
| uint8 array [T, H, W, 3] | 1.96 | 0.0007 mm vs the file-path call; fps None |
| list of uint8 arrays [H, W, 3] | 1.72 | 0.0006 mm vs the file-path call; fps None |

## Tracker boxes stretched by stray mask pixels

Source: `parity/stretched_boxes.json` (per-instance rows under `per_stretched_instance`). 39 of 211 SAM 3 boxes overlap the box of their mask's largest connected component by less than 0.9 IoU; 11 by less than 0.5. 206 of 211 boxes are exactly the box of the whole mask. The request was repeated with the stretched boxes replaced by the main-component boxes (`inputs/frames_main_component_boxes.json`).

| Request | Hip midpoint moved on the 39 stretched instances (mm): median / p95 / max | Largest move on the other 172 (mm) | Deviation from neighbouring frames, given boxes (mm): median / p95 / max | The same with main-component boxes |
| --- | --- | --- | --- | --- |
| masks_intrinsics | 12.6 / 49.9 / 60.2 | 0.0019 | 9.7 / 39.6 / 84.2 | 11.5 / 36.3 / 56.8 |
| boxes_default | 25.4 / 83.0 / 94.3 | 0.0031 | 16.2 / 56.1 / 180.0 | 17.0 / 51.6 / 121.3 |

## Server with `--dtype float32`

Sources: `server_float32/` (command, log, responses, timings, memory), `parity/server_float32_vs_reference.json`. Reference: the BF16 reference outputs.

```
vllm serve $HF_HUB_CACHE/models--jetjodh--sam-3d-body-dinov3/snapshots/1f026b2cc9076fd460243dae553cff9b0dcd199d --omni --host 127.0.0.1 --port 8433 --served-model-name sam-3d-body-dinov3 --dtype float32
server ready after 103 s
after startup: 14280 MiB
after the requests: 14352 MiB
```

| Request | HTTP | Seconds per repetition | 3D keypoints vs BF16 reference (mm), max / mean | 2D keypoints (px) | Translation (mm) |
| --- | --- | --- | --- | --- | --- |
| boxes_default | 200 | 9.17, 8.50, 8.47 | 32.6609 / 0.3800 | 12.4169 / 0.1243 | 17.9238 / 0.8447 |
| masks_default | 200 | 8.65, 8.58, 8.64 | 12.0653 / 0.3578 | 6.1462 / 0.0975 | 22.2383 / 0.7935 |

## Hub id instead of a local directory

Sources: `server_hub_id/` (code of the final commit). The server was started with the Hub id of the ungated copy, an empty Hub cache, and neither `HF_HUB_OFFLINE` nor `HF_TOKEN` set, so it resolved the id and downloaded the config, the checkpoint and the rig itself (`downloaded_files.txt`).

```
vllm serve jetjodh/sam-3d-body-dinov3 --omni --host 127.0.0.1 --port 8436
server ready after 190 s
boxes_default 200 3.410897
masks_default 200 1.939287
masks_intrinsics_vertices 200 2.577833
```

Its responses against this run's responses (from the local snapshot of the same revision), largest absolute difference over 211 bodies:

| Request | Bodies | 3D keypoints (mm) | Translation (mm) | 2D keypoints (px) | Vertices (mm) |
| --- | --- | --- | --- | --- | --- |
| boxes_default | 211 | 0.0009 | 0.0040 | 0.0005 || — |
| masks_default | 211 | 0.0008 | 0.0040 | 0.0008 || — |
| masks_intrinsics_vertices | 211 | 0.0011 | 0.0024 | 0.0007 | 0.98 |

The vertices differ by at most one float16 step (0.98 mm at that magnitude); the other fields are equal.

With the revision pinned as documented (`server_hub_id/pinned_revision/`: `--revision 1f026b2cc9076fd460243dae553cff9b0dcd199d`), the boxes-and-masks request is within 0.0008 mm in 3D keypoints, 0.004 mm in translation and 0.0008 px of this run, and `Omni(model="jetjodh/sam-3d-body-dinov3", revision=...)` returns the same 211 bodies within 0.0008 mm.

On the measured commit that id was not recognized, and the server exited with "did not resolve to a registered Omni pipeline". Before the final commit, the three Hub calls behind a repository id were run against the same repository outside the server with an empty cache:

| Call | Seconds | Bytes | SHA-256 |
| --- | --- | --- | --- |
| `get_hf_file_bytes(model_config.yaml)` | 0.1 | 1488 | 1012fc3f39cb5e90e3f8fbadf7bded31604bfafdce0321d17a7c1a2d3f08b88d |
| `download_weights_from_hf_specific(assets/mhr_model.pt)` | 1.3 | 696110248 | 352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc |
| `DiffusersPipelineLoader._prepare_weights(model.ckpt)` | 5.6 | 2109129346 | b5a2f9d305dd02626b967aa2e86021fba07065df66ce7a7e00ffb9664f150abf |

## Provenance

Rig asset against the MHR release (`provenance/mhr_rig.txt`, from `scripts/provenance_mhr_rig.py`):

```
release archive: https://github.com/facebookresearch/MHR/releases/download/v1.2.2/assets.zip
sha256 of the archive (198943157 bytes): e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94

sha256 of assets/mhr_model.pt in the archive (696110248 bytes):
  352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc
sha256 of assets/mhr_model.pt in the checkpoint snapshot 1f026b2cc9076fd460243dae553cff9b0dcd199d (696110248 bytes):
  352e271a6c42729c68554ceaea0c955e866970160c31e35506d782dc0f7377bc
identical: True
```

Official repository against the ungated copy (`provenance/hub_tree_comparison.json`, from `scripts/provenance_hub_listing.py`; listings fetched anonymously): `facebook/sam-3d-body-dinov3` at `11aaa346c7204874a1cbafe3d39a979080b2c55a` (gated: manual), `jetjodh/sam-3d-body-dinov3` at `1f026b2cc9076fd460243dae553cff9b0dcd199d` (gated: False).

| File | Official: bytes, git blob | Copy: bytes, git blob | Identical |
| --- | --- | --- | --- |
| `.gitattributes` | not listed | 1519, `a6344aac8c09253b3b630fb776ae94478aa0275b` | False |
| `LICENSE` | 8204, `e58d758cc3d92e6d1a57b52f7e4d203d02a67e98` | 8204, `e58d758cc3d92e6d1a57b52f7e4d203d02a67e98` | True |
| `README.md` | 5761, `87854edda30f437223c3103f1c0d33b78815acef` | 5737, `2902b4785610a2e457aabe32f091457edd05934a` | False |
| `assets/mhr_model.pt` | 696110248, `6e67294a1b91c304465a0e3392ea8ab9c4d81af9` | 696110248, `6e67294a1b91c304465a0e3392ea8ab9c4d81af9` | True |
| `model.ckpt` | 2109129346, `245c34983d39a78fa4c1b42d2f5f60cf918fb102` | 2109129346, `245c34983d39a78fa4c1b42d2f5f60cf918fb102` | True |
| `model_config.yaml` | 1488, `c43c46e52f41c76094a6fdfe12aee0348213a82b` | 1488, `c43c46e52f41c76094a6fdfe12aee0348213a82b` | True |

For the two LFS files the blob is the LFS pointer, which holds the SHA-256 and size of the file; the Hub masks the SHA-256 itself for the gated repository. The pointer blob id recomputed from the copy's SHA-256 and size equals both listings (`pointer_blob_recomputed_from_the_copy_sha256_and_size`).

Wheel contents (`provenance/wheel_sam_licensed_files.txt`):

```
wheel: vllm_omni-0.34.0rc2.dev423+gd22f52051-py3-none-any.whl (2736 files), built from a clone of the final commit in a scratch directory with
  git clone --shared -b model/sam-3d-body <worktree> <scratch>/clone && cd <scratch>/clone && uv build --wheel --out-dir <scratch>/wheel/dist .
(build log: provenance/wheel_build.log; the version string carries the commit)

files under vllm_omni/diffusion/models/sam3d_body/sam_licensed/ in the wheel (bytes, sha256, path):
    8191  45000ae4936d9555b4958ba37e657ef49f199bba36b0dda03a813533384aa579  vllm_omni/diffusion/models/sam3d_body/sam_licensed/LICENSE
    4569  201fb8581a3fd7e0250873b3393c854881d42113caeeefd68f60cd2e9346049b  vllm_omni/diffusion/models/sam3d_body/sam_licensed/NOTICE
     488  43b92666b33360b730e6114e3ce1b33d689157ec706ce9a359ae4572efb68834  vllm_omni/diffusion/models/sam3d_body/sam_licensed/__init__.py
    2890  1aff46e442c5df84197a430a897b481c2c89d98eca2d86735f9bc8e5dc792369  vllm_omni/diffusion/models/sam3d_body/sam_licensed/keypoints.py
    7919  ff0884f0fd3d46a1d43f770cccacbc68745375a67f49d0fc9c8887f7e3d0b607  vllm_omni/diffusion/models/sam3d_body/sam_licensed/mhr_params.py
   39827  8bb93b09f0721dda77643883a219ad98965fac6291225b1a95d48140c96ad49a  vllm_omni/diffusion/models/sam3d_body/sam_licensed/sam3d_body_model.py
    4304  df10be141c93121c695992e3b621589cbebb1f478932da244cdba08c48ffded3  vllm_omni/diffusion/models/sam3d_body/sam_licensed/transforms.py
```

## Figures in the documentation against this run

This table compares the text of the measured commit. The final commit (`checks/measured_to_final.diff`) widens the meshes request to 2.6 to 2.7 s, the single-crop forward to 70 to 90 ms, the reference to 72 to 73 ms and 126 to 130 ms per body, and the repeat bound to about 0.002 mm in 3D keypoints and 0.01 mm in camera translation (an independent review measured 0.0013 mm and 0.006 mm), to cover this run and the back-to-back pair.


The API page (`docs/serving/video_bodies_api.md`) and the recipe (`recipes/facebook/SAM-3D-Body-B300.md`) of the final commit quote the figures below. Timings are given there as ranges or rounded values, because they differ between runs; the ranges come from earlier runs whose files are not in this bundle. The last column is computed by `scripts/make_numbers_md.py`: "within" when this run's value lies in the stated range or rounds to the stated figure, "OUTSIDE" otherwise.

| Documentation says | This run | |
| --- | --- | --- |
| Request with boxes only: 1.9 s | 1.90 s | within |
| Request with boxes and masks: 1.9 to 2.0 s | 1.96 s (1.99 s with intrinsics) | within |
| Request with meshes: about 2.6 s | 2.67 s | within |
| Still image, two people: 0.12 s | 0.122 s | within |
| Responses 1.6 MB, 27.7 MB with meshes, 17 kB for the still image | 1.60 MB, 27.67 MB, 17.5 kB | within |
| A mesh adds about 124 kB; a body without its mesh takes about 7.6 kB | 123.6 kB; 7.59 kB | within |
| About 7 ms per body in full batches | 6.89 ms | within |
| A single-crop forward takes 70 to 85 ms | 70.9 ms | within |
| Two concurrent requests: one after about 2 s | 2.01 to 2.04 s | within |
| Two concurrent requests: the other after 3.7 to 3.9 s | 3.83 to 3.87 s | within |
| Warm-up from a few seconds to half a minute | 10 s | within |
| Startup of one and a half to two and a half minutes | 153 s | within |
| First request after startup 2.6 to 3.5 s | 2.70 s | within |
| Weights and rig 2.5 GiB; a 64-crop forward peaks at 6.0 GiB; recipe: 9.5 GiB for 128 | 2.46, 5.98, 9.46 GiB | within |
| Server process held 10 GiB of GPU memory after startup and after the requests | 10162 and 10234 MiB | within |
| Other requests delayed by about 0.1 s while 4096 instances (7 MiB) are decoded | 0.11 s | within |
| About half a second for a `frames` part at the size limit | 0.44 s at 36 MiB (the limit is 32 MiB); up to 0.56 s at 17 MiB | within |
| 0.5 to 0.8 s while the response for 4096 bodies is rendered | 0.71 to 0.73 s | within |
| Recipe: one forward about 105 ms (8 crops), 245 ms (32), 445 ms (64), 840 ms (128) | 107, 240, 441, 840 ms | within |
| Recipe: 7 ms per body at 64 crops, 6.6 ms at 128 | 6.89 and 6.56 ms | within |
| Recipe: reference 73 ms network and 126 ms end to end per body, peak 3.5 GiB | 73.3 and 126.3 ms, 3.45 GiB | within |
| Recipe at the measured commit: port about 80 ms per body at batch 1; at the final commit: 80 to 90 ms | 89.8 ms (repetitions 80.0 to 95.9 ms, median call 80.1 ms) | outside at the measured commit; within at the final commit |
| Recipe at the measured commit: port about 44 ms per body at the reference's batching; at the final commit: 44 to 47 ms | 46.5 ms (repetitions 45.7 to 49.7 ms, median call 81.8 ms) | outside at the measured commit; within at the final commit |
| Recipe at the measured commit: port about 7 ms per body at 64 crops, 7.4 to 7.7 ms end to end; at the final commit: 7.4 to 8.0 ms | 7.06 ms and 8.00 ms (repetitions 7.53 to 8.61 ms) | end to end outside at the measured commit; within at the final commit |
| Recipe: boxes only within 0.02 mm (3D keypoints, translation) and 0.01 px of the reference | 0.0107 mm, 0.0047 mm, 0.0044 px | within |
| Recipe: with masks within 0.05 mm and 0.02 px of the reference | 0.0196 mm, 0.0310 mm, 0.0144 px | within |
| Recipe: two runs of the same request differ by up to 0.001 mm | 0.0007 mm | within |
| Recipe: batch invariance below 0.01 mm (boxes at 8, 64, 128; masks at 8, 128) | 0.0032 mm | within |
| Recipe: with masks, 64-crop batches differ from single crops by 0.02 mm | 0.0194 mm | within |
| Recipe: concurrent requests equal sequential ones to less than 0.01 mm | 0.0023 mm | within |
| Recipe: vLLM's attention setting moves outputs by 0.25 mm on average, up to 11 mm (17 mm translation) | 0.24 to 0.26 mm, 11.2 mm (16.8 mm) | within |
| Recipe: FP32 backbone 0.4 mm on average, up to 33 mm (22 mm translation) | 0.36 to 0.38 mm, 32.7 mm (22.2 mm) | within |
| Recipe: FP32 64-crop forward 2.4 s instead of 0.45 s, 9.7 GiB peak | 2.42 s, 0.44 s, 9.71 GiB | within |
| Stretched boxes: 39 of 211, 11 beyond twice the area | 39 of 211, 11 | within |
| Stretched boxes: bodies up to 6 cm apart (9 cm without masks); recipe: 13 mm median and 60 mm at most (25 mm and 94 mm without masks) | 12.6 and 60.2 mm; 25.4 and 94.3 mm | within |
| Jitter of fully visible people: 7 and 20 mm median, up to 30 and 102 mm | 7.2 and 20.0 mm; 29.8 and 101.9 mm | within |
| Jitter: up to 1.2 m while people leave the frame | 1198 mm | within |
| Focal length 629 px instead of 960 px: distance 0.93 to 0.99 times that ratio; keypoints 32 mm apart on average | 629.4 and 960.5 px; 0.933 to 0.986; 32.4 mm | within |
| Float16 moves a vertex coordinate by at most 0.5 mm (recipe: 0.08 mm on average) | 0.488 mm, 0.077 mm | within |

Figures this run fell outside of at the measured commit: the three port rows of the recipe's performance table. They were widened at the final commit to cover this run.

The node's CPUs were shared with other jobs during the run; `logs/node_load.txt` has its load average from 00:01:54 UTC on (the run started at 23:44 UTC, `performance/port.json` was written first). In `performance/port.json` the per-repetition totals of the batch-1, per-frame and end-to-end scopes are spread wider than in the other scopes, while their median per-call times are not.

Not backed by a file in this bundle: the upper ends of the ranges for the warm-up, the startup and the first request after startup, and the 3.0 s for the request with meshes on a shared GPU (earlier runs); and the general statements that a box much larger than the person or covering two people degrades the result, that a child or a very tall person is placed too far or too near, and that truncated bodies are completed by guesswork. `PIL` frames for `Omni.generate` are covered by a unit test only.

## Checks on the measured commit

Commit: `d22f52051b80312e74becef3bead3cfbafebd620`. The checks on the final commit are in `final_commit/`.

| Check | Result | File |
| --- | --- | --- |
| Comments added by `git diff 7680212cd...HEAD` outside Markdown (license headers and tool directives exempt) | `0 added comment line(s) in 28 non-Markdown file(s)` | `checks/added_comments.txt` |
| Classes and functions of the new files without a docstring | `0 of 184 classes and functions (plus modules) lack a docstring` | `checks/docstrings.txt` |
| `pytest tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py` | 95 passed, 39 warnings in 102.37s (0:01:42) | `checks/pytest_new_tests.txt` |
| Wider set: `pytest tests/diffusion/models/sam3d_body tests/entrypoints/openai_api/test_video_bodies.py tests/entrypoints/openai_api/test_api_server_guards.py tests/model_tests/diffusion/test_alignment.py tests/diffusion/test_diffusion_output_formatter.py tests/diffusion/lora tests/diffusion/model_loader/test_diffusers_loader.py tests/diffusion/test_diffusion_output_metadata.py tests/diffusion/models/video_depth_anything tests/entrypoints/openai_api/test_video_server.py tests/entrypoints/test_utils.py tests/diffusion/test_mossimage_registry.py tests/diffusion/models/qwen_image_21/test_registry.py` | 1144 passed, 4 skipped, 42 warnings in 1287.08s (0:21:27) | `checks/pytest_wider_set.txt` |
| `pre-commit run --from-ref origin/main --to-ref HEAD` | 14 hooks pass, 1 fail: `mypy-3.10` reports 6 errors (`model_metadata.py:55`, `output_formatter.py:66`, `output_formatter.py:156`, `output_formatter.py:179`, `output_formatter.py:391`, `output_formatter.py:401`), all on lines the commit does not touch; CI skips that hook | `checks/pre_commit.txt`, `checks/mypy_preexisting.txt` |
| `mkdocs build --strict` in a clone of the branch | Documentation built in 180.46 seconds; exit 0 | `checks/mkdocs_build_strict.log` |

Tests of the wider set that did not pass: none.
