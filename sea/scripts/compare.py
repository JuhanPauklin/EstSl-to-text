"""Compare SEA segmentation + alignment outputs between pose sources.

usage: compare.py <ref_name> <other_name> [...]   (names are subfolders of seg/ and aligned/)
Writes results/compare.json and prints a summary.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pympi
import webvtt

VID = "1610194073"
FPS = 25
ROOT = Path(__file__).resolve().parents[1]
SEG_SUB = "E4s-1_30_50"


def segs(name, tier):
    e = pympi.Elan.Eaf(str(ROOT / "seg" / name / SEG_SUB / f"{VID}.eaf"))
    return np.array([(a[0] / 1000, a[1] / 1000) for a in e.get_annotation_data_for_tier(tier)])


def frame_labels(s, n):
    lab = np.zeros(n, bool)
    for a, b in s:
        lab[int(round(a * FPS)):int(round(b * FPS))] = True
    return lab


def boundary_f1(ref, hyp, tol):
    """greedy one-to-one matching of boundary times within tol seconds"""
    ref, hyp = np.sort(ref), np.sort(hyp)
    used = np.zeros(len(hyp), bool)
    tp = 0
    for r in ref:
        d = np.abs(hyp - r)
        d[used] = np.inf
        j = int(np.argmin(d)) if len(d) else -1
        if j >= 0 and d[j] <= tol:
            used[j] = True
            tp += 1
    p = tp / max(len(hyp), 1)
    rc = tp / max(len(ref), 1)
    return 2 * p * rc / max(p + rc, 1e-9)


def seg_f1_iou(ref, hyp, thr):
    tp, used = 0, set()
    for a, b in ref:
        inter = np.clip(np.minimum(b, hyp[:, 1]) - np.maximum(a, hyp[:, 0]), 0, None)
        union = np.maximum(b, hyp[:, 1]) - np.minimum(a, hyp[:, 0])
        iou = inter / union
        for j in np.argsort(-iou):
            if iou[j] < thr:
                break
            if j not in used:
                used.add(j)
                tp += 1
                break
    p, r = tp / len(hyp), tp / len(ref)
    return 2 * p * r / max(p + r, 1e-9)


def nearest_abs(ref, hyp):
    return np.array([np.min(np.abs(hyp - r)) for r in ref])


def cues(path):
    return np.array([(c.start_in_seconds, c.end_in_seconds) for c in webvtt.read(str(path))])


def main():
    ref_name, others = sys.argv[1], sys.argv[2:]
    n = 11200
    out = {}
    ref_sign, ref_sent = segs(ref_name, "SIGN"), segs(ref_name, "SENTENCE")
    ref_cues = cues(ROOT / "aligned" / ref_name / f"{VID}.vtt")
    orig = cues(ROOT / "subs" / f"{VID}.vtt")
    for name in [ref_name] + others:
        s, st = segs(name, "SIGN"), segs(name, "SENTENCE")
        c = cues(ROOT / "aligned" / name / f"{VID}.vtt")
        d = s[:, 1] - s[:, 0]
        r = {
            "sign_segments": len(s),
            "sentence_segments": len(st),
            "sign_dur_median_s": float(np.median(d)),
            "signing_fraction": float(frame_labels(s, n).mean()),
            "cue_shift_vs_original_median_s": [float(np.median(c[:, 0] - orig[:, 0])),
                                               float(np.median(c[:, 1] - orig[:, 1]))],
        }
        if name != ref_name:
            lr, lh = frame_labels(ref_sign, n), frame_labels(s, n)
            rb = np.concatenate([ref_sign[:, 0], ref_sign[:, 1]])
            hb = np.concatenate([s[:, 0], s[:, 1]])
            na = nearest_abs(rb, hb)
            r["vs_ref"] = {
                "frame_agreement_sign_vs_nonsign": float((lr == lh).mean()),
                "frame_iou_signing": float((lr & lh).sum() / (lr | lh).sum()),
                "boundary_f1@0.04s(1f)": boundary_f1(rb, hb, 0.041),
                "boundary_f1@0.12s(3f)": boundary_f1(rb, hb, 0.121),
                "boundary_f1@0.2s(5f)": boundary_f1(rb, hb, 0.201),
                "boundary_nearest_abs_median_s": float(np.median(na)),
                "sign_seg_f1@IoU0.5": seg_f1_iou(ref_sign, s, 0.5),
                "sentence_seg_f1@IoU0.5": seg_f1_iou(ref_sent, st, 0.5),
            }
            ds, de = c[:, 0] - ref_cues[:, 0], c[:, 1] - ref_cues[:, 1]
            r["aligned_cues_vs_ref"] = {
                "n_cues": len(c),
                "start_abs_diff_mean/median_s": [float(np.abs(ds).mean()), float(np.median(np.abs(ds)))],
                "end_abs_diff_mean/median_s": [float(np.abs(de).mean()), float(np.median(np.abs(de)))],
                "start_identical_frac": float((np.abs(ds) < 0.02).mean()),
                "end_identical_frac": float((np.abs(de) < 0.02).mean()),
                "start_within_0.5s": float((np.abs(ds) <= 0.5).mean()),
                "start_within_1s": float((np.abs(ds) <= 1.0).mean()),
                "end_within_0.5s": float((np.abs(de) <= 0.5).mean()),
                "end_within_1s": float((np.abs(de) <= 1.0).mean()),
                "max_abs_diff_s": float(max(np.abs(ds).max(), np.abs(de).max())),
                "per_cue": [[i + 1, round(float(orig[i, 0]), 2), round(float(ref_cues[i, 0]), 2), round(float(c[i, 0]), 2),
                             round(float(ref_cues[i, 1]), 2), round(float(c[i, 1]), 2)] for i in range(len(c))],
            }
        out[name] = r
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "compare.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in out.items():
        print("==", k)
        for kk, vv in v.items():
            if isinstance(vv, dict):
                for a, b in vv.items():
                    if a != "per_cue":
                        print(f"   {kk}.{a}: {np.round(b, 3) if not isinstance(b, int) else b}")
            else:
                print(f"   {kk}: {np.round(vv, 3)}")


if __name__ == "__main__":
    main()
