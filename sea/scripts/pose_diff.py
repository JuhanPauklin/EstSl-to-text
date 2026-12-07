"""Keypoint-level comparison of MediaPipe vs converted RTMPose .pose files, and make an
ablation copy of the MediaPipe file with z set to 0 (to separate 'no depth' from 'other detector')."""
import json
from pathlib import Path

import numpy as np
from pose_format import Pose

ROOT = Path(__file__).resolve().parents[1]
VID = "1610194073"


def load(name):
    with open(ROOT / "poses" / name / f"{VID}.pose", "rb") as f:
        p = Pose.read(f.read())
    return p.get_components(["POSE_LANDMARKS", "LEFT_HAND_LANDMARKS", "RIGHT_HAND_LANDMARKS"])


def main():
    mp, rt = load("mediapipe"), load("rtmpose")
    a, b = np.ma.getdata(mp.body.data)[:, 0, :, :2], np.ma.getdata(rt.body.data)[:, 0, :, :2]
    ca, cb = mp.body.confidence[:, 0], rt.body.confidence[:, 0]
    sw = np.linalg.norm(a[:, 11] - a[:, 12], axis=-1)  # MP shoulder width
    res = {}
    names = {"l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16,
             "l_hand_wrist": 33, "r_hand_wrist": 54, "l_hand_index_tip": 33 + 8, "r_hand_index_tip": 54 + 8}
    both_body = (ca[:, 11] > 0.5) & (cb[:, 11] > 0.5) & (sw > 1)
    res["frames_mp_body_found"] = float((ca[:, 11] > 0).mean())
    res["frames_used_for_body_err"] = int(both_body.sum())
    for k, i in names.items():
        m = both_body & (ca[:, i] > 0) & (cb[:, i] > 0)
        e = np.linalg.norm(a[m, i] - b[m, i], axis=-1) / sw[m]
        res[f"{k}_err_median_shoulderwidths"] = float(np.median(e))
        res[f"{k}_err_p90_shoulderwidths"] = float(np.percentile(e, 90))
    for side, off in [("left", 33), ("right", 54)]:
        pa, pb = ca[:, off] > 0, cb[:, off] > 0
        res[f"{side}_hand_present_mp"] = float(pa.mean())
        res[f"{side}_hand_present_rtm"] = float(pb.mean())
        res[f"{side}_hand_presence_agreement"] = float((pa == pb).mean())
    z = np.ma.getdata(mp.body.data)[:, 0, :, 2]
    res["mp_hand_z_std_px"] = float(np.std(z[ca[:, 33] > 0, 33:54]))
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "pose_diff.json").write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k}: {round(v, 3)}")

    # ablation: MediaPipe with z = 0
    with open(ROOT / "poses" / "mediapipe" / f"{VID}.pose", "rb") as f:
        full = Pose.read(f.read())
    full.body.data[..., 2] = 0
    (ROOT / "poses" / "mediapipe_noz").mkdir(exist_ok=True)
    with open(ROOT / "poses" / "mediapipe_noz" / f"{VID}.pose", "wb") as f:
        full.write(f)


if __name__ == "__main__":
    main()
