"""Metadata and frame helpers for Uni-Sign preprocessing of the studio clips."""

import json
from pathlib import Path

import numpy as np


class StudioDataset:
    """Load studio pose/text examples from the preprocessing manifest."""

    def __init__(self, root, split, samples_path=None):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        self.root = Path(root)
        path = Path(samples_path or self.root / "samples.jsonl")
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        seen = set()
        self.samples = []
        for row in rows:
            sample_id = row["id"]
            if sample_id in seen:
                raise ValueError(f"Duplicate studio sample ID: {sample_id}")
            seen.add(sample_id)
            if row["split"] not in {"train", "val", "test"}:
                raise ValueError(f"Invalid split for {sample_id}: {row['split']}")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Missing target text for studio sample {sample_id}")
            if not isinstance(row.get("pose_file"), str) or not row["pose_file"]:
                raise ValueError(f"Missing pose_file for studio sample {sample_id}")
            if row["split"] == split:
                self.samples.append(row)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        pose_path = self.root / row["pose_file"]
        with np.load(pose_path, allow_pickle=False) as archive:
            missing = {"keypoints", "scores"} - set(archive.files)
            if missing:
                raise ValueError(f"Missing {sorted(missing)} in studio pose archive {pose_path}")
            keypoints = archive["keypoints"]
            scores = archive["scores"]

        if keypoints.ndim != 3 or keypoints.shape[1:] != (133, 2):
            raise ValueError(f"Invalid keypoints shape in {pose_path}: {keypoints.shape}")
        if scores.shape != keypoints.shape[:2]:
            raise ValueError(f"Invalid scores shape in {pose_path}: {scores.shape}")
        if "frames" in row and len(keypoints) != row["frames"]:
            raise ValueError(
                f"Frame count mismatch for {row['id']}: {len(keypoints)} != {row['frames']}"
            )
        return {
            "keypoints": keypoints,
            "scores": scores,
            "text": row["text"],
            "metadata": row,
        }


def build_studio_samples(data_root, split_path):
    """Read sentence annotations and pair each one with its indexed video clip."""
    data_root = Path(data_root)
    split_data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    split_rows = split_data["clips"]
    split_by_id = {row["id"]: row["split"] for row in split_rows}
    if len(split_by_id) != len(split_rows):
        raise ValueError(f"Duplicate IDs in split manifest: {split_path}")

    annotations = sorted((data_root / "sentences").rglob("*_sentence.json"))
    if not annotations:
        raise ValueError(f"No sentence annotations found under {data_root / 'sentences'}")

    samples = []
    seen = set()
    for path in annotations:
        row = json.loads(path.read_text(encoding="utf-8"))
        sample_id = row["id"]
        if sample_id in seen:
            raise ValueError(f"Duplicate sentence ID: {sample_id}")
        seen.add(sample_id)

        first_frame, last_frame = int(row["first_frame"]), int(row["last_frame"])
        frame_count = int(row["frames"])
        if (
            first_frame < 0
            or last_frame < first_frame
            or frame_count != last_frame - first_frame + 1
        ):
            raise ValueError(f"Inconsistent frame bounds in {path}")
        if float(row["fps"]) <= 0 or not row["text"].strip():
            raise ValueError(f"Invalid frame rate or empty target text in {path}")
        if sample_id not in split_by_id:
            raise ValueError(f"No split entry for sentence {sample_id}")
        if split_by_id[sample_id] not in {"train", "val", "test"}:
            raise ValueError(f"Invalid split for sentence {sample_id}: {split_by_id[sample_id]}")

        video_index = int(row["index"]) - 1
        if video_index < 0:
            raise ValueError(f"Invalid sentence index in {path}: {row['index']}")
        video_name = f"{row['video']}_{video_index}.mp4"
        video_path = data_root / "video" / video_name
        if not video_path.is_file():
            raise FileNotFoundError(f"Expected sentence video for {sample_id}: {video_path}")

        samples.append(
            {
                **row,
                "video_file": video_path.relative_to(data_root).as_posix(),
                "pose_file": f"poses/{sample_id}.npz",
                "split": split_by_id[sample_id],
            }
        )

    if seen != set(split_by_id):
        missing = sorted(set(split_by_id) - seen)
        extra = sorted(seen - set(split_by_id))
        raise ValueError(f"Split/annotation IDs differ; missing={missing}, extra={extra}")
    return samples


def normalize_wholebody_frame(keypoints, scores, width, height):
    """Return one Uni-Sign-format (133, 2) normalized pose and (133,) scores."""
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if keypoints.ndim == 2:
        keypoints = keypoints[None]
    if scores.ndim == 1:
        scores = scores[None]
    if keypoints.ndim != 3 or keypoints.shape[1:] != (133, 2):
        raise ValueError(f"Expected Wholebody keypoints shaped (N, 133, 2), got {keypoints.shape}")
    if scores.shape != keypoints.shape[:2]:
        raise ValueError(
            f"Expected Wholebody scores shaped {keypoints.shape[:2]}, got {scores.shape}"
        )
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid video frame size: {width}x{height}")

    if not len(keypoints):
        return np.zeros((133, 2), dtype=np.float32), np.zeros(133, dtype=np.float32)

    # Uni-Sign's extractor keeps the first detected person for each frame.
    xy = keypoints[0] / np.array([width, height], dtype=np.float32)
    confidence = scores[0].copy()
    valid = np.isfinite(xy).all(axis=-1) & np.isfinite(confidence)
    xy[~valid] = 0
    confidence[~valid] = 0
    return xy, confidence
