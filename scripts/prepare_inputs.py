"""Build the request files from the public clip and the SAM 3 answer. Run from the evidence directory.

inputs/frames.json            the `frames` array of the SAM 3 /v1/videos/segmentations response, unchanged
inputs/intrinsics_per_frame.json   one 3x3 per video frame (list form)
inputs/intrinsics_single.json      one 3x3 for all frames
inputs/park_frame_040.png, inputs/frames_still.json   frame 40 as a still image with its two people
The focal lengths come from Depth Anything 3 (DA3-LARGE-1.1) run on this clip for every 4th frame
(inputs/da3_focal_lengths.json, in pixels of the 480x832 clip); a frame takes the estimate of the nearest earlier
sampled frame, fy = fx and the principal point is the image center. The single matrix uses the median focal length.
"""
import json, statistics
import av
W, H = 480, 832
seg = json.load(open("inputs/sam3_segmentation_response.json"))
assert (seg["width"], seg["height"], seg["num_frames"]) == (W, H, 124)
json.dump(seg["frames"], open("inputs/frames.json", "w"))
fx = json.load(open("inputs/da3_focal_lengths.json"))["fx_every_4th_frame"]
K = lambda f: [[f, 0.0, W / 2.0], [0.0, f, H / 2.0], [0.0, 0.0, 1.0]]
json.dump([K(fx[min(i // 4, len(fx) - 1)]) for i in range(124)], open("inputs/intrinsics_per_frame.json", "w"))
json.dump(K(statistics.median(fx)), open("inputs/intrinsics_single.json", "w"))
with av.open("inputs/park-two-people-dog.mp4") as c:
    for i, frame in enumerate(c.decode(video=0)):
        if i == 40:
            frame.to_image().save("inputs/park_frame_040.png")
            break
json.dump([{"frame_index": 0, "instances": seg["frames"][40]["instances"]}], open("inputs/frames_still.json", "w"))
print("instances", sum(len(f["instances"]) for f in seg["frames"]), "frames with people", sum(bool(f["instances"]) for f in seg["frames"]),
      "median fx", statistics.median(fx), "fx range", min(fx), max(fx))
