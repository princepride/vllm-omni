# Evidence bundle: Depth Anything 3 in vLLM-Omni

Raw outputs, benchmark records and scripts behind the numbers of the pull
request "[Model] Add Depth Anything 3 depth and camera estimation".
`numbers.md` holds every table with the file it comes from; `environment.json`
pins the revisions, checkpoints, hardware and software; `SHA256SUMS` lists every
file.

The measurements outside `final_commit/` were made on one NVIDIA B300 (GPU 0)
with the vLLM-Omni commit named `measured_commit` in `environment.json`
(`fcd77ca20`). The runs in `final_commit/` were made on `02df080e8`
(`final_commit/logs/measured_commit.txt`). The final commit of the branch is
`0d2c476a5` (`environment.json`, `final_commit`); it differs from `02df080e8`
only in three sentences of the API page and the recipe and in the commit
message, and `checks/pre-commit_final_commit.log` is `pre-commit` on it.
`checks/measured_to_final.diff` is the complete difference from `fcd77ca20` to
the final commit. It changes documentation, docstrings and tests, and one
piece of code that does not touch the numerics: a video file is closed before
decoding starts and reopened by the frame iterator, so a request that is
rejected from its frame count holds no open file.

`final_commit/` holds the runs made on `02df080e8`: parity for all six
repositories, one head-against-reference performance pair (Large-1.1, FP16),
the served Large-1.1 requests (with `server/large11_vs_measured_run.json`,
which shows that cameras, fields, depth and confidence are identical to the measured run's; the H.264 bytes of the depth video were identical in these runs but are not guaranteed to be across runs), and
measurements that exist only there: a server started with `--dtype float32`
(`server/small_fp32/`, compared with the reference in FP32), the 1.0
repositories `DA3-LARGE` and `DA3-GIANT` over HTTP (`server/large/`,
`server/giant/`), the stage split of a request (`perf/stage_split_*.json`; the `_omp1`, `_omp1_repeat` and `_omp8` files ran with `OMP_NUM_THREADS` set to 1 and 8, the others without a limit; the log of `stage_split_large11.json` was overwritten by a later run and is not kept)
and the depth head's memory with and without the port's chunking
(`capacity/head_chunk_memory_large11.json`), plus the tests and the
documentation build on that commit (`checks/pytest_new_and_touched_02df080e8.log`,
`checks/pre-commit.log`, `checks/mkdocs_build.log`). Other jobs used the node's
CPUs and GPUs during these runs (load average 6 to 30 on 24 cores), so their
timings are slower than the measured run's; outputs and memory are not
affected.

`parity/attention_backend_504.json` (script `scripts/attention_backend.py`)
runs the unmodified reference alone, without vLLM imported, with PyTorch's
cuDNN scaled-dot-product-attention backend enabled and disabled.

The reference implementation is
<https://github.com/ByteDance-Seed/Depth-Anything-3> at
`3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`, unmodified, installed editable
(`pip install --no-deps -e`) into a virtual environment that shares the
site-packages of the vLLM-Omni environment, so both implementations run on the
same PyTorch build. `moviepy`, `pycolmap`, `evo`, `trimesh` and `plyfile`, which
the reference imports for its export formats but never calls during inference,
are replaced by stub modules (`scripts/common.py`).

## Inputs

| File | Source | Properties |
| --- | --- | --- |
| `inputs/robot_unitree.mp4` | `assets/examples/robot_unitree.mp4` of the reference repository (Apache-2.0) | 1024x576, H.264, 49.4 fps, 175 frames in the header, 174 decodable; moving camera |
| `inputs/own-park-two-people-dog.mp4` | the contributors' own generated clip; no third-party footage | 480x832, H.264, 24 fps, 124 frames; static camera |

No other input was used. View sets (`scripts/common.py`, `STRIDES`):

| Name | robot | park | Used by |
| --- | --- | --- | --- |
| `default` | every 2nd frame, 87 views | every frame, 124 views | what a request without `frame_stride` samples; parity, performance, server |
| `parity` | every 5th frame, 35 views | every 4th frame, 31 views | parity, precision drift, focal lengths |
| `raw` | every 25th frame, 7 views | every 16th frame, 8 views | `return_depth=true` responses small enough to publish |

## How to reproduce

`scripts/env_ref.sh`, `scripts/env_omni.sh` and `scripts/serve_and_measure.sh`
take the locations of the vLLM-Omni checkout and of the two virtual
environments from `DA3_WORKTREE`, `DA3_REF_VENV` and `DA3_OMNI_VENV`; their
defaults, which pointed into the home directory of the machine the bundle was
made on, are written relative to `$HOME` here. Checkpoints come from the
Hugging Face cache (`HF_HUB_CACHE`), at the revisions in `environment.json`.

```bash
# The reference and its environment
git clone https://github.com/ByteDance-Seed/Depth-Anything-3
git -C Depth-Anything-3 checkout 3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
uv venv --python <vllm-omni venv>/bin/python venv
echo "<vllm-omni venv>/lib/python3.12/site-packages" > venv/lib/python3.12/site-packages/_vllm_omni_base.pth
VIRTUAL_ENV=$PWD/venv uv pip install --no-deps -e Depth-Anything-3
VIRTUAL_ENV=$PWD/venv uv pip install addict

# Everything measured on the GPU, in order (about two hours on a B300)
cd scripts
DA3_ONLINE_CACHE=<empty directory> ./run_all_measurements.sh

# Tables, environment record, checks
./env_omni.sh write_environment.py <measured commit> <final commit>
python make_numbers.py > numbers.generated.md
python ../checks/diff_checks.py <worktree> <base commit> > ../checks/diff_checks.txt
```

`numbers.md` is the output of `make_numbers.py` between a hand-written
introduction and three hand-written closing sections (the results in
`checks/`, a summary, and the claims of the first pull request text that
changed).

`run_all_measurements.sh` runs, with the exact arguments used:

| Step | Command (in `scripts/`) | Output |
| --- | --- | --- |
| Parity at 504, six repositories | `./env_ref.sh parity.py small base large large11 giant giant11` | `parity/parity_504_<model>.json` |
| Parity at 1008, Large-1.1 | `RES=1008 ./env_ref.sh parity.py large11` and the same with `TF32=0` | `parity/parity_1008_large11.json`, `parity/parity_1008_notf32_large11.json` |
| Depth-head chunk sizes at 1008 | `./env_omni.sh head_chunk_diag.py large11 1008` | `parity/head_chunk_1008_large11.json` |
| Head versus reference | `./env_ref.sh perf.py <reference\|port> <model> <fp16\|bf16>` for Small, Base, Large-1.1, Giant-1.1 | `perf/perf_<model>_<precision>_<side>.json` |
| Capacity | `./env_omni.sh capacity.py <model> <precision> <HxW,...> <views,...> <label>` (eight calls, see the script) | `capacity/capacity_*.json` |
| Server, four sizes | `./serve_and_measure.sh <model> <repository> <port> [online]` | `server/<model>/` |
| Offline | `./env_omni.sh offline_generate.py large11 robot 5` | `offline/offline_large11_robot.{json,npz}` |

## Files

### `parity/`

- `parity_504_<model>.json`: for each clip, on the `parity` view set, the
  port against the reference in FP32 and under BF16 and FP16 autocast (maximum
  and mean absolute and relative difference of depth, confidence, extrinsics
  and intrinsics, bit-identity, the reference view each side picked); whether
  the preprocessing is byte-identical; the drift of BF16 and FP16 against FP32
  with the reference view free and fixed; the focal lengths of the camera
  decoder and of the reference's ray head; and the port against the reference
  on the `default` view set (`default_view_set`). Also how many checkpoint
  tensors were loaded and skipped by the port's strict loader.
- `parity_1008_large11.json`, `parity_1008_notf32_large11.json`: the same at
  `input_size` 1008, where the port's depth head decodes fewer views per chunk
  than the reference; with PyTorch's default TF32 convolutions and with TF32
  disabled.
- `head_chunk_1008_large11.json`: the port's head on the same encoder features
  for chunk sizes 1, 2, the port's own, 4, 8 (the reference's) and all views.

### `perf/`, `capacity/`

Raw records with every repetition's time (`seconds`), the median, minimum and
maximum, peak allocated and reserved memory, and for `perf/` SHA-256 hashes of
the depth and extrinsics outputs of each side.

### `server/<model>/` (small, base, large11, giant11)

| File | Content |
| --- | --- |
| `command.txt`, `server.log` | the serve command and the server's log (colour codes removed) |
| `<clip>_default.json` | the response of a request without options: depth MP4 (base64) and cameras |
| `<clip>_default_depth.mp4` | that depth video as a playable file |
| `<clip>_stride<k>_raw.json` | the response of `frame_stride=<k>`, `return_depth=true`: depth MP4, cameras, and an NPZ with float16 `depth` and `conf` |
| `<clip>_stride<k>_raw_depth.mp4` | its depth video |
| `<clip>_default_reference_cameras.npz` | reference outputs for the frames of the default request: raw `extrinsics` and `intrinsics` (float32, network resolution, reference-view world frame) |
| `<clip>_stride<k>_reference.npz` | reference outputs for the frames of the raw request: `depth` and `conf` (stored as float16, network resolution), `extrinsics`, `intrinsics` (float32) |
| `requests.json` | every request's time for each repetition, response sizes, the probed properties of the MP4 files (frame count, fps, duration), rejected requests with status and body, peak `nvidia-smi` memory |
| `comparison.json` | responses against the reference: cameras, depth and confidence, the depth MP4 against a rendering of the reference depth, camera motion |

The `ERROR` lines in each `server.log` are the two start-up lines of the generic
Transformers-config probe ("Error parsing config ... `model_type`", which any
repository whose `config.json` has no `model_type` triggers) and the tracebacks
of the five requests that were sent to be rejected (`requests.json`,
`errors`); each log has 34 responses with status 200 and 5 with status 400.

The reference depth for the 87 and 124 views of the default requests is not
stored (it would add about 300 MB); `scripts/server_compare.py` recomputes it
to compare the depth video. The small server was started without
`HF_HUB_OFFLINE` and with an empty Hub cache, so it resolved the repository id
and downloaded the checkpoint itself; the other three used the local cache
with `HF_HUB_OFFLINE=1`.

### `offline/`

The payload `Omni.generate` returned for one clip (`.npz`: float16 depth and
confidence, float64 cameras) and its summary.

### `checks/`

- `diff_checks.py`, `diff_checks.txt`: added comment lines and missing
  docstrings in the branch's diff (both zero).
- `pytest_*.log`, `pre-commit.log`, `mkdocs_build.log`: test, hook and
  documentation build results on the final commit. The two errors in
  `pytest_wider_*.log` are real-model LoRA tests whose engine cannot start on
  this machine: Triton compiles a CUDA helper at start-up and `Python.h` is
  not installed. They do not load code of this change. The documentation was
  built in a separate virtual environment that holds MkDocs 1.6.1 and the
  plugins `mkdocs.yml` names, with the checkout on `PYTHONPATH`.
- `measured_to_final.diff`: the difference between the measured and the final
  commit.

## Not run

- `DA3-LARGE` and `DA3-GIANT` (the 1.0 repositories) are not in the
  performance or capacity runs; they were served on the final commit only.
- `Omni.generate` was run for Large-1.1 on the robot clip only.
- No concurrent requests and no throughput measurement; every server handled
  one request at a time.
- A server with `--dtype float32` was started for Small only
  (`final_commit/server/small_fp32/`).
- `input_size` values other than 504 and 1008, and 1008 for models other than
  Large-1.1, were not measured.
- One GPU model only (NVIDIA B300). Nothing was run on CPU except the unit
  tests.
- The repository's full test suite and its CI lanes were not run; `checks/`
  holds the suites of the touched code only.
- The cause of the reference's 8-view depth-head chunk departing from every
  other chunk size at `input_size` 1008 with TF32 disabled
  (`parity/head_chunk_1008_large11.json`) was not investigated.

## Notes on how the runs were made

- `run_all_measurements.sh` was invoked twice: the first invocation produced
  the six `parity/parity_504_*.json` files and was stopped during the 1008
  step, which was then restricted to the `parity` view set; the second
  (`SKIP_PARITY_504=1`) produced everything else. The code under test did not
  change in between.
- Jobs of other users ran on GPUs 1 and 2 and on the CPUs of the same host
  during the measurements. Every timing is recorded per repetition.
- `server/<model>/server.log`, `logs/`, `checks/*.log` and the JSON records
  had the home directory, the Hub cache location and the scratch directory of
  the machine replaced by `$HOME`, `$HF_HUB_CACHE` and `<scratch>`, and
  terminal colour codes removed; nothing else was edited.
- vLLM disables PyTorch's cuDNN scaled-dot-product-attention backend when it is
  imported. `parity.py`, `perf.py` and `server_compare.py` import `vllm_omni`
  in the process that runs the reference as well, so both sides use the same
  attention kernel; `environment.json` records the backend flags. In FP32 the
  setting makes no difference to the reference; under BF16 or FP16 autocast it
  does (`parity/attention_backend_504.json`), so the identity of the autocast
  results holds against a reference run with vLLM's setting.
- `DA3_GPU`, `DA3_REPO_TAG`, `DA3_REF_PRECISION` and `DA3_SERVE_ARGS` select
  the GPU, the repository for a differently named server directory, the
  reference precision of `server_compare.py` and extra `vllm serve` arguments;
  `final_commit/server/*/command.txt` records each server's command.
