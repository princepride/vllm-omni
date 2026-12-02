"""Are the saved responses of two server runs the same? Compares cameras, depth video bytes and NPZ arrays.

Usage: python compare_responses.py <server directory A> <server directory B>   (prints one JSON object)
"""

import base64
import glob
import io
import json
import os
import sys

import numpy as np

first, second = sys.argv[1], sys.argv[2]
result = {}
for path in sorted(glob.glob(os.path.join(first, "*_default.json")) + glob.glob(os.path.join(first, "*_raw.json"))):
    name = os.path.basename(path)
    a, b = json.load(open(path)), json.load(open(os.path.join(second, name)))
    entry = {"cameras_equal": a["cameras"] == b["cameras"], "frame_indices_equal": a["frame_indices"] == b["frame_indices"],
             "depth_video_bytes_equal": a["video"] == b["video"],
             "fields_equal": all(a[key] == b[key] for key in ("width", "height", "num_frames", "fps", "metric", "inverse", "depth_min", "depth_max"))}
    if a["depth"] is not None:
        x, y = np.load(io.BytesIO(base64.b64decode(a["depth"]))), np.load(io.BytesIO(base64.b64decode(b["depth"])))
        entry["depth_equal"] = bool(np.array_equal(x["depth"], y["depth"]))
        entry["conf_equal"] = bool(np.array_equal(x["conf"], y["conf"]))
    result[name] = entry
print(json.dumps({"first": first, "second": second, "responses": result}, indent=1))
