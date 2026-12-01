"""Draw the SERVER's response onto the public clip: a contact sheet and a short overlay video.

Input: server/masks_intrinsics_vertices.json (bodies with masks, per-frame intrinsics and meshes).
Per body: the request box, the 70 keypoints' skeleton from `skeleton`, body keypoints, mesh vertices as dots
(vertices + camera_translation projected with the request's K) and the distance camera_translation.z.
Run from the evidence directory:  python scripts/overlays.py
Writes overlays/contact_sheet.png and overlays/overlay.mp4.
"""
import base64, io, json
from fractions import Fraction
import av, cv2
import numpy as np

r = json.load(open("server/masks_intrinsics_vertices.json"))
Ks = json.load(open("inputs/intrinsics_per_frame.json"))
z = np.load(io.BytesIO(base64.b64decode(r["vertices"])))
row = {(int(f), int(i)): n for n, (f, i) in enumerate(zip(z["frame_index"], z["id"]))}
by_frame = {f["frame_index"]: f["bodies"] for f in r["frames"]}
COLORS = [(0, 255, 0), (255, 160, 0)]
with av.open("inputs/park-two-people-dog.mp4") as c:
    frames = [f.to_ndarray(format="bgr24") for f in c.decode(video=0)]


def draw(index):
    img = frames[index].copy()
    for body in by_frame.get(index, []):
        color = COLORS[body["id"] % 2]
        p = z["vertices"][row[(index, body["id"])]].astype(np.float64) + np.array(body["camera_translation"])
        uv = (np.array(Ks[index]) @ (p / p[:, 2:]).T).T[:, :2]
        for u, v in uv[::4]:
            if 0 <= u < img.shape[1] and 0 <= v < img.shape[0]:
                img[int(v), int(u)] = (215, 215, 215)
        k2 = np.array(body["keypoints_2d"])
        for a, b in r["skeleton"]:
            cv2.line(img, tuple(int(t) for t in k2[a]), tuple(int(t) for t in k2[b]), color, 1, cv2.LINE_AA)
        for j, (u, v) in enumerate(k2):
            if j < 21 or j >= 63:
                cv2.circle(img, (int(u), int(v)), 2, color, -1, cv2.LINE_AA)
        x0, y0, x1, y1 = [int(t) for t in body["box"]]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 1)
        cv2.putText(img, "id%d z=%.2fm" % (body["id"], body["camera_translation"][2]), (x0 + 2, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    cv2.putText(img, f"frame {index}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


cv2.imwrite("overlays/contact_sheet.png", np.hstack([draw(i) for i in (0, 20, 40, 60, 80, 100)]))
with av.open("overlays/overlay.mp4", mode="w") as out:
    stream = out.add_stream("libx264", rate=Fraction(r["fps"]).limit_denominator(1001))
    stream.width, stream.height, stream.pix_fmt = r["width"], r["height"], "yuv420p"
    stream.options = {"crf": "23"}
    for i in range(len(frames)):
        for packet in stream.encode(av.VideoFrame.from_ndarray(draw(i), format="bgr24")):
            out.mux(packet)
    for packet in stream.encode():
        out.mux(packet)
print("bodies drawn:", sum(len(b) for b in by_frame.values()), "frames:", len(frames))
