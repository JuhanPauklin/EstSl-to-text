"""Read sentence clips and reuse a fixed text-group split."""

import hashlib
import json
import unicodedata
from pathlib import Path

import numpy as np


def text_group(text):
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def build_manifest(root):
    root = Path(root)
    rows = []
    for path in sorted((root / "sentences").rglob("*_sentence.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        stem = path.name.removesuffix("_sentence.json")
        pose = path.with_name(stem + "_mediapipe_points.npz")
        if not pose.exists():
            raise FileNotFoundError(pose)
        rows.append(
            {
                **row,
                "pose_path": str(pose.relative_to(root)),
                "text_group": text_group(row["text"]),
                "duration_s": row["frames"] / row["fps"],
            }
        )
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Empty dataset or duplicate clip IDs")
    return rows


def annotation_fingerprint(root):
    digest = hashlib.sha256()
    root = Path(root)
    for path in sorted((root / "sentences").rglob("*_sentence.json")):
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def create_split(rows, fingerprint, seed=42):
    groups = np.array(sorted({r["text_group"] for r in rows}))
    np.random.default_rng(seed).shuffle(groups)
    n_train, n_val = int(0.70 * len(groups)), int(0.15 * len(groups))
    assignment = {
        g: ("train" if i < n_train else "val" if i < n_train + n_val else "test")
        for i, g in enumerate(groups)
    }
    return {
        "seed": seed,
        "annotation_sha256": fingerprint,
        "method": "normalized text groups, 70/15/15; same as exploration notebook",
        "clips": [
            {"id": r["id"], "text_group": r["text_group"], "split": assignment[r["text_group"]]}
            for r in rows
        ],
    }


def load_split(rows, path, fingerprint):
    saved = json.loads(Path(path).read_text(encoding="utf-8"))
    if saved["annotation_sha256"] != fingerprint:
        raise ValueError("Annotations changed since the split was saved. Review the split first.")
    clips = saved["clips"]
    index = {r["id"]: r for r in clips}
    if len(index) != len(clips) or set(index) != {r["id"] for r in rows}:
        raise ValueError("Split IDs do not match the dataset")
    group_splits = {}
    output = []
    for row in rows:
        entry = index[row["id"]]
        group, split = row["text_group"], entry["split"]
        if entry["text_group"] != group or split not in {"train", "val", "test"}:
            raise ValueError("Invalid split entry")
        if group in group_splits and group_splits[group] != split:
            raise ValueError("A text group crosses splits")
        group_splits[group] = split
        output.append({**row, "split": split})
    return output


def load_pose(root, row):
    with np.load(Path(root) / row["pose_path"], allow_pickle=False) as archive:
        return {key: archive[key] for key in ["pose", "left_hand", "right_hand", "pose_names"]}
