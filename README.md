# SAM 3D Body in vLLM-Omni: evidence bundle

Raw inputs, outputs, logs and scripts behind the numbers of the pull request
that adds `Sam3DBodyPipeline` and `POST /v1/videos/bodies` to vLLM-Omni.
`numbers.md` lists every table with the file it comes from.

Everything on the vLLM-Omni side was measured on commit `d22f52051`
(`logs/measured_commit.txt`) with a clean worktree
(`logs/worktree_status_at_measurement.txt` is empty), by one run of
`scripts/run_port_measurements.sh`, and the checks in `checks/` ran on it. The
final commit of the branch is in `checks/final_commit.txt`;
`checks/measured_to_final.diff` is the complete difference. It changes the
recipe's and the API page's figures (widened to cover this run and the
back-to-back pair below), one docstring, and two pieces of code that do not
touch the numerics: the API helpers import the keypoint names from the
SAM-licensed package when they render a response instead of at module load,
with a test that the API server imports without that package; and
`checkpoints.py` also recognizes the ungated Hub copies
`jetjodh/sam-3d-body-dinov3` and `jetjodh/sam-3d-body-vith`, with the API page
and recipe now serving the former pinned to revision `1f026b2c`. `pytest.txt`
in `final_commit/` ran on `71ba1bce7`; the final commit after it changes
documentation only.
`final_commit/` holds the checks on the final commit (`pytest.txt`,
`pre_commit.txt`, `added_comments.txt`, `docstrings.txt`) and, in `server/`, a
served comparison made on `be6104b18`, the commit before the final one, whose
code differs only in the Hub ids `checkpoints.py` recognizes: boxes only,
with masks, and with meshes, 211 bodies each, all within 0.0015 mm in 3D
keypoints, 0.0034 mm in camera translation and 0.0007 px of this run's
responses, vertices within one float16 step. `server_hub_id/` is the same
comparison for the final commit's code, served by Hub id from an empty cache;
`server_hub_id/pinned_revision/` is the documented command with `--revision`
pinned (one request) and `Omni.generate` with the same revision.

`performance/same_session/` is a second performance pair, made by an
independent reviewer on code equal to the measured commit's: the reference
(`perf_reference.py`) and then the port (`perf_port.py`) back to back on the
same GPU under the same node load (`node_load.txt`). The main run's
`performance/reference.json` was made hours before `performance/port.json`. Nothing was patched for the
measurements: the pipeline is built by its own constructor and loaded through
its own `load_weights`, with the production chunk size (64 crops per forward)
and the production defaults.

## Environment

| Item | Value |
| --- | --- |
| GPU | 1x NVIDIA B300 SXM6 AC, driver 595.112.07, 275040 MiB |
| OS, Python | Ubuntu 24.04.4 LTS, Python 3.12.3 |
| PyTorch, CUDA | 2.14.0+cu130, CUDA 13.0 |
| Transformers | 5.22.2 |
| vLLM | 0.34.0 |
| vLLM-Omni | commit in `logs/measured_commit.txt`, on `main` at `7680212cd` |
| Reference implementation | `facebookresearch/sam-3d-body` at `b5c765a0d89d789985e186d396315e7590887b94`, unedited, `inference_type="body"` |
| Checkpoint | `jetjodh/sam-3d-body-dinov3`, revision `1f026b2cc9076fd460243dae553cff9b0dcd199d`: an ungated repository whose `model.ckpt`, `model_config.yaml`, `assets/mhr_model.pt` and `LICENSE` equal those of the gated `facebook/sam-3d-body-dinov3` (`provenance/hub_tree_comparison.json`), used from a local snapshot |
| Tracker (inputs only) | SAM 3, `jetjodh/sam3` revision `1aa50ce07302cb375f85d8084b68a0fb378b8d85`, served by vLLM-Omni from the same branch |

The bundle holds no model weights and no file from the checkpoint repository.

## Inputs (`inputs/`)

| File | Content |
| --- | --- |
| `park-two-people-dog.mp4` | The test clip: 124 frames, 480x832, 24 fps, two people and a dog |
| `sam3_segmentation_response.json` | The complete answer of `POST /v1/videos/segmentations` (SAM 3, prompt `person`) for the clip: 211 person instances (id 0 on 113 frames, id 1 on 98) with boxes and masks. Server log: `logs/sam3_serve.log` |
| `frames.json` | The `frames` array of that answer, unchanged; this is the `frames` field of every request |
| `da3_focal_lengths.json` | Focal lengths estimated by Depth Anything 3 for every 4th frame |
| `intrinsics_per_frame.json`, `intrinsics_single.json` | One 3x3 matrix per frame, and one for all frames (median focal length) |
| `park_frame_040.png`, `frames_still.json` | Frame 40 as a still image, with its two people |

`scripts/prepare_inputs.py` derives all of them from the clip, the SAM 3
answer and the focal lengths.

## Reference side (`reference/`, `performance/reference.json`)

| File | Content | Script |
| --- | --- | --- |
| `reference/boxes_default.npz`, `masks_default.npz`, `masks_intrinsics.npz`, `boxes_single_intrinsics.npz` | Reference outputs for the four requests: `process_one_image` per frame with the same boxes, masks and intrinsics. `masks_intrinsics.npz` also holds the float32 vertices | `scripts/reference_run.py` |
| `reference/still.npz` | The same for the still image | `scripts/reference_run.py` |
| `reference/reference_run_meta.json` | Commit, checkpoint, PyTorch, attention kernel setting | `scripts/reference_run.py` |
| `performance/reference.json` | Latency of every call and peak memory, network and end to end | `scripts/perf_reference.py` |

`scripts/reference_common.py` loads the reference through
`scripts/reference_env/common.py`, which stubs three import-time-only
dependencies instead of editing the clone. Logs: `logs/reference_run.log`,
`logs/perf_reference.log`. The reference files do not depend on the vLLM-Omni
commit and were produced once, on the same GPU.

## vLLM-Omni side

| File | Content | Script |
| --- | --- | --- |
| `performance/port.json` | Latency of every forward and peak memory at batch 1, at the reference's per-frame batching and at the production chunk size; end to end `estimate` | `scripts/perf_port.py` |
| `capacity/forward_capacity.json`, `capacity/forward_capacity_float32.json` | One forward of 1 to 256 crops: latency of every repetition, peak allocated and reserved memory; BF16 and FP32 backbone | `scripts/capacity.py` |
| `capacity/event_loop_stall.json` | How long request decoding and response rendering stall the server's event loop | `scripts/event_loop_stall.py` |
| `parity/batch_invariance.json` | The production run against single crops and batches of 8 and 128; the same request twice | `scripts/batch_invariance.py` |
| `parity/mask_residual.json` | Every layer of the mask encoder in batches of 8, 19, 60, 64 and 128 against single crops, with cuDNN and without | `scripts/mask_residual.py` |
| `parity/attribution.json` | Backbone feature equality with the reference's backbone; outputs under vLLM's attention setting; outputs with an FP32 backbone; the production pipeline for scale | `scripts/attribution.py` |
| `server/serve.log`, `server/startup.txt` | Log of `vllm serve <snapshot> --omni --host 127.0.0.1 --port 8432 --served-model-name sam-3d-body-dinov3` and its time to readiness | `scripts/run_port_measurements.sh` |
| `server/boxes_default.json`, `masks_default.json`, `masks_intrinsics.json`, `boxes_single_intrinsics.json`, `masks_intrinsics_vertices.json`, `still.json` | The server's responses: boxes only, with masks, with per-frame intrinsics, with one intrinsics matrix, with meshes, a still image | `scripts/server_requests.sh` |
| `server/first_request_after_startup.json`, `concurrent_*.json`, `degenerate_boxes.json` | The first response after startup, three pairs of concurrent requests, a one-pixel box and a box that collapses in float32 | `scripts/server_requests.sh` |
| `server/timings.tsv`, `server/gpu_memory.log`, `server/errors.txt` | Time of every request, `nvidia-smi` memory after startup and after the requests, the answers to eight invalid requests | `scripts/server_requests.sh` |
| `offline/video_as_file_path.npz`, `offline/video_as_array.npz`, `offline/video_as_list_of_frames.npz`, `server/offline_generate.json` | The payloads `Omni.generate` returned with the video as a path (with meshes), an array and a list of frames, and their summary | `scripts/offline_generate.py` |
| `server_float32/` | A server started with `--dtype float32`: `command.txt`, `serve.log`, `startup.txt`, the responses to the boxes-only and the boxes-and-masks request, `timings.tsv`, `gpu_memory.log`; compared with the BF16 reference in `parity/server_float32_vs_reference.json` | `scripts/server_variant.sh`, `scripts/server_variant_compare.py` |
| `server_hub_id/` | A server of the final commit's code started with the Hub id `jetjodh/sam-3d-body-dinov3`, an empty Hub cache and no token: `command.txt`, `serve.log`, `startup.txt`, the files it downloaded (`downloaded_files.txt`), three responses (boxes only, with masks, with meshes), `timings.txt` and `vs_measured_run.json` (the responses against this run's) | the command in `command.txt` and the three requests of `scripts/server_requests.sh` |
| `parity/server_vs_reference.json` | The server's responses against the reference outputs, field by field; float16 meshes against float32 reference vertices with the rounding separated; concurrent against sequential; still against video | `scripts/server_compare.py` |
| `parity/server_stats.json` | Effect of the focal length; frame-to-frame jitter | `scripts/server_stats.py` |
| `parity/stretched_boxes.json`, `inputs/frames_main_component_boxes.json`, `server/masks_intrinsics_main_component_boxes.json`, `server/boxes_default_main_component_boxes.json` | Which tracker boxes are stretched by stray mask pixels, the requests repeated with those boxes replaced by the box of the mask's largest connected component, and how far the bodies move | `scripts/stretched_boxes.py` |
| `overlays/contact_sheet.png`, `overlays/overlay.mp4` | The server's response with masks, intrinsics and meshes drawn onto the clip: request boxes, skeleton, mesh vertices, distance | `scripts/overlays.py` |
| `logs/*.log` | Output of each script; `logs/run_port_measurements.log` is the driver's summary, `logs/worktree_status_at_measurement.txt` the (empty) `git status --short` of the measured tree, `logs/node_load.txt` the node's load average during the second half of the run | |
| `numbers.md` | Every table for the pull request with its file, the documentation's figures against this run, and the checks | `scripts/make_numbers_md.py`; `scripts/make_numbers.py` prints the tables |

## Checks (`checks/`)

| File | Content |
| --- | --- |
| `final_commit.txt`, `measured_to_final.diff` | The final commit and its difference from the measured commit; the other files below ran on the measured commit, and the checks on the final commit are in `final_commit/` |
| `added_comments.txt` | `python scripts/check_added_comments.py <repo> 7680212cd`: comments added by `git diff 7680212cd...HEAD` outside Markdown, license headers and tool directives exempt |
| `docstrings.txt` | `python scripts/check_docstrings.py <repo>`: classes and functions of the new files without a docstring |
| `pytest_new_tests.txt`, `pytest_wider_set.txt` | The new tests, and a wider set around the shared files the change touches (commands in `numbers.md`) |
| `pre_commit.txt`, `mypy_preexisting.txt` | `pre-commit run --from-ref origin/main --to-ref HEAD`, and `git blame` for the lines `mypy-3.10` reports |
| `mkdocs_build_strict.log` | `mkdocs build --strict` in a clone of the branch |

## Provenance (`provenance/`)

| File | Content | Script |
| --- | --- | --- |
| `mhr_rig.txt` | The URL and SHA-256 of the MHR release v1.2.2 archive, the SHA-256 of `assets/mhr_model.pt` inside it and of the checkpoint's asset, and the archive's listing and license header | `scripts/provenance_mhr_rig.py` |
| `hub_tree_facebook__sam-3d-body-dinov3.json`, `hub_tree_jetjodh__sam-3d-body-dinov3.json`, `hub_tree_comparison.json` | The Hub's public file listings of the gated official repository and of the ungated copy, fetched anonymously, and their comparison by size and git blob id | `scripts/provenance_hub_listing.py` |
| `hub_download_helpers.json` | The three Hub calls the pipeline and its loader make for a repository id, run against the ungated copy outside the server with an empty cache: what each downloaded, with SHA-256 | `scripts/hub_download_helpers.py` |
| `wheel_sam_licensed_files.txt`, `wheel_build.log` | The files under `sam_licensed/` in a wheel built from a clone of the final commit, and the build log | commands in the file |

## Reproducing

```bash
# reference environment: scripts/reference_env/common.py, a clone of facebookresearch/sam-3d-body at b5c765a0 in
# sam-3d-body/, and a venv with torch, yacs and roma, all in $REFERENCE_DIR
cd evidence
export CUDA_VISIBLE_DEVICES=0 HF_HUB_CACHE=<hub cache holding the checkpoint snapshot>
export REFERENCE_DIR=<reference environment> SAM3D_BODY_SNAPSHOT=<snapshot directory>
$REFERENCE_DIR/venv/bin/python scripts/reference_run.py   > logs/reference_run.log 2>&1
$REFERENCE_DIR/venv/bin/python scripts/perf_reference.py  > logs/perf_reference.log 2>&1
WORKTREE=<vllm-omni checkout> PY=<its python> REFERENCE_PY=$REFERENCE_DIR/venv/bin/python \
  HUB_SCRATCH_CACHE=<empty directory> scripts/run_port_measurements.sh 8432
python scripts/make_numbers_md.py                       # numbers.md (calls scripts/make_numbers.py for the tables)
python scripts/provenance_mhr_rig.py <scratch directory>   # provenance/mhr_rig.txt, downloads the MHR release archive
python scripts/provenance_hub_listing.py                # provenance/hub_tree_*.json, anonymous Hub listings
```

`scripts/run_port_measurements.sh` also starts the two server variants
(`scripts/server_variant.sh`: `--dtype float32`, and the Hub id with the empty
cache `HUB_SCRATCH_CACHE`) and runs `scripts/hub_download_helpers.py`.

`scripts/attribution.py` needs one interpreter that imports both
implementations: here the reference venv, which sees vLLM-Omni's packages.
`scripts/port_common.py` reads the snapshot path from `SAM3D_BODY_SNAPSHOT`;
the reference side takes it from `SNAPS` in `scripts/reference_env/common.py`.

The tracker input was produced once, before the runs above, by serving SAM 3
from the same branch and passing its answer on unchanged:

```bash
vllm serve jetjodh/sam3 --omni --host 127.0.0.1 --port 8431 --served-model-name sam3 > logs/sam3_serve.log 2>&1 &
curl -s http://127.0.0.1:8431/v1/videos/segmentations -F "video=@inputs/park-two-people-dog.mp4" -F "prompt=person" \
  -o inputs/sam3_segmentation_response.json
python scripts/prepare_inputs.py
```

## What was not run

- The official gated repository id `facebook/sam-3d-body-dinov3`: no access
  token was available.
- The measured run's servers all ran from a local directory. Resolving and
  downloading a Hub id through the server was run on the final commit only,
  with the ungated copy (`server_hub_id/`).
- `--dtype float32` beyond the two requests in `server_float32/` and the
  in-process measurements (`parity/attribution.json`,
  `capacity/forward_capacity_float32.json`).
- The reference at batch sizes other than its own (the people of one frame):
  its `process_one_image` takes one image.
- More than one clip, more than two people per frame, other resolutions, and
  other GPUs.
- Accuracy against ground truth: every comparison is against the reference
  implementation, not against measured 3D poses.
- Displacements of more than a few centimetres from stretched tracker boxes:
  on this clip the stretched boxes move the body by at most 6 cm with masks
  and 9 cm without (`parity/stretched_boxes.json`).
- Repetitions of the whole run: the bundle holds one run. Timings on this
  node vary between runs by a few percent while other jobs use it; the
  documentation gives ranges, and `numbers.md` sets them against this run.
- Repetitions of a server request beyond the first: every repetition is timed
  (`server/timings.tsv`), the first response of each request is kept.
- Transformers versions other than 5.22.2.
- The repository's full test suite and CI levels above the local runs listed
  under `checks/`.

## Notes

- Home-directory prefixes in logs were replaced by `~` and the scratch
  directory in `provenance/wheel_build.log` by `<scratch>`; no other output
  was edited.
- The reference-side files were produced several hours before the vLLM-Omni
  run, on the same GPU. During the vLLM-Omni run other jobs were using the
  node's CPUs and two other GPUs. `scripts/perf_port.py` ran first, and its small-batch timings in
  `performance/port.json` are slower than in earlier runs; `numbers.md` marks
  the documentation figures this run falls outside of. The two sides of the
  performance table were therefore not measured under the same load.
  `logs/node_load.txt` holds the load average from 00:01:54 UTC on, sampled
  every 30 s; it was above 60 at that time.
- Two scripts differ from what ran in one respect: `scripts/reference_common.py`
  had the reference directory as a built-in default when the reference files
  were produced and now reads it from `REFERENCE_DIR`, and
  `scripts/reference_env/common.py` is the reference environment's loader
  without its helpers for other clips and their local paths.
- `scripts/check_added_comments.py` and `scripts/check_docstrings.py` produce
  `checks/added_comments.txt` and `checks/docstrings.txt`;
  `scripts/make_numbers_md.py` writes `numbers.md`.
- `SHA256SUMS` covers every other file: `sha256sum -c SHA256SUMS`.
