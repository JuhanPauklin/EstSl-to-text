"""Convert an ERR EstSL RTMPose episode (COCO-WholeBody 133, crop-normalized x/y) into a
MediaPipe-Holistic-layout .pose file that the SEA segmenter can read unchanged.

The segmenter only reads POSE_LANDMARKS (33), LEFT_HAND_LANDMARKS (21) and
RIGHT_HAND_LANDMARKS (21). Face is written but fully masked.

Known gaps vs. real MediaPipe:
  * z is 0 everywhere (RTMPose is 2D). The E4 model's normalize_hands_3d and optical-flow
    features see no depth.
  * MediaPipe drops a whole hand when it is not found; RTMPose always outputs one. A hand is
    masked when its mean keypoint score is below --hand-threshold.
  * MediaPipe pose points with no COCO counterpart are approximated (see BODY_MAP).
"""
import argparse
import glob
import json
import os

import numpy as np
from pose_format import Pose
from pose_format.numpy import NumPyPoseBody
from pose_format.utils.holistic import formatted_holistic_pose

F = 23  # COCO-WholeBody face offset (68 iBUG points: 23..90)
LH, RH = 91, 112  # hand offsets; 21 points in the same order as MediaPipe hands

# MediaPipe POSE_LANDMARKS index -> list of COCO-WholeBody indices (averaged)
BODY_MAP = {
    0: [0],                     # nose
    1: [F + 42], 2: [1], 3: [F + 45],      # left eye inner / eye / outer (subject's left)
    4: [F + 39], 5: [2], 6: [F + 36],      # right eye inner / eye / outer
    7: [3], 8: [4],                         # ears
    9: [F + 54], 10: [F + 48],              # mouth left / right
    11: [5], 12: [6], 13: [7], 14: [8], 15: [9], 16: [10],
    17: [LH + 17], 18: [RH + 17],           # pinky  -> pinky MCP
    19: [LH + 5], 20: [RH + 5],             # index  -> index MCP
    21: [LH + 2], 22: [RH + 2],             # thumb  -> thumb MCP
    23: [11], 24: [12], 25: [13], 26: [14], 27: [15], 28: [16],
    29: [19], 30: [22], 31: [17], 32: [20],  # heel, foot index (big toe)
}


def load_episode(ep_dir):
    files = sorted(glob.glob(os.path.join(ep_dir, "chunks", "*.npz")))
    k = np.concatenate([np.load(f)["keypoints"] for f in files])
    s = np.concatenate([np.load(f)["scores"] for f in files])
    with open(os.path.join(ep_dir, "config.json"), encoding="utf-8") as fh:
        cfg = json.load(fh)
    return k, s, cfg


def presenter_mask(k, s, body_thr=0.6, pos_tol=0.08, size_tol=0.25, min_run=5):
    """True where the tracked person looks like the studio presenter: confident upper body,
    nose near the episode's typical presenter position and shoulder width near typical size.
    The reference is the median over confident frames (the presenter is on screen most of the time).
    Runs shorter than min_run frames are flipped to remove flicker."""
    body = s[:, [0, 5, 6]].mean(1)
    nose = k[:, 0]
    sw = np.linalg.norm(k[:, 5] - k[:, 6], axis=-1)
    conf = body > 0.8
    ref_nose, ref_sw = np.nanmedian(nose[conf], 0), np.nanmedian(sw[conf])
    m = (body > body_thr) & (np.linalg.norm(nose - ref_nose, axis=-1) < pos_tol) \
        & (np.abs(sw / ref_sw - 1) < size_tol)
    m = np.nan_to_num(m).astype(bool)
    # remove short runs (both directions)
    for val in (True, False):
        i = 0
        while i < len(m):
            j = i
            while j < len(m) and m[j] == m[i]:
                j += 1
            if m[i] == val and j - i < min_run:
                m[i:j] = not val
            i = j
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument("episode_dir")
    p.add_argument("out")
    p.add_argument("--hand-threshold", type=float, default=0.35)
    p.add_argument("--presenter-gate", action="store_true",
                   help="blank frames whose person is not the presenter (intro graphics, cutaways)")
    p.add_argument("--gate-json", help="write per-frame presenter mask to this .json")
    a = p.parse_args()

    k, s, cfg = load_episode(a.episode_dir)
    if a.presenter_gate:
        presenter = presenter_mask(k, s)
        print(f"presenter gate: keeps {presenter.mean():.1%} of frames")
        s = s * presenter[:, None]
        if a.gate_json:
            with open(a.gate_json, "w") as fh:
                json.dump({"fps": cfg["fps"], "presenter": presenter.astype(int).tolist()}, fh)
    x0, y0, cw, ch = cfg["crop_xywh"]
    W, H = cfg["source_size"]
    px = np.stack([k[..., 0] * cw + x0, k[..., 1] * ch + y0], -1)  # full-frame pixels
    valid = ~np.isnan(px).any(-1)
    px = np.nan_to_num(px)
    s = np.where(valid, s, 0.0)

    T = len(px)
    pose = formatted_holistic_pose(W, H, additional_face_points=10)
    n_points = sum(len(c.points) for c in pose.header.components)
    data = np.zeros((T, 1, n_points, 3), np.float32)
    conf = np.zeros((T, 1, n_points), np.float32)

    def off(name):
        return pose.header._get_point_index(name, pose.header.components[[c.name for c in pose.header.components].index(name)].points[0])

    pb, lh, rh = off("POSE_LANDMARKS"), off("LEFT_HAND_LANDMARKS"), off("RIGHT_HAND_LANDMARKS")

    for mp_i, coco in BODY_MAP.items():
        data[:, 0, pb + mp_i, :2] = px[:, coco].mean(1)
        conf[:, 0, pb + mp_i] = s[:, coco].min(1)

    for dst, src in [(lh, LH), (rh, RH)]:
        keep = s[:, src:src + 21].mean(1) >= a.hand_threshold
        data[:, 0, dst:dst + 21, :2] = px[:, src:src + 21] * keep[:, None, None]
        conf[:, 0, dst:dst + 21] = np.where(keep[:, None], np.maximum(s[:, src:src + 21], 1e-3), 0)
        print(f"hand at {src}: present in {keep.mean():.1%} of frames")

    # body points that are NaN in RTMPose -> masked
    data_masked = np.ma.masked_array(data, mask=np.repeat((conf == 0)[..., None], 3, -1))
    pose = Pose(pose.header, NumPyPoseBody(fps=cfg["fps"], data=data_masked, confidence=conf))
    with open(a.out, "wb") as fh:
        pose.write(fh)
    print("wrote", a.out, data.shape)


if __name__ == "__main__":
    main()
