"""Load the ERR v1 release and adapt stories to Uni-Sign's pose-only dataset."""

import json
import pickle
from pathlib import Path

import numpy as np


class ERRDataset:
    def __init__(self, root, split=None, samples_path=None, splits_path=None):
        """samples_path/splits_path default to the copies inside root."""
        self.root = Path(root)
        samples_path = Path(samples_path or self.root / "samples.jsonl")
        rows = [
            json.loads(line)
            for line in samples_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if split is not None:
            splits_path = Path(splits_path or self.root / "splits.json")
            splits = json.loads(splits_path.read_text(encoding="utf-8"))
            allowed = set(splits["samples"][split])
            rows = [row for row in rows if row["id"] in allowed]
        self.samples = rows

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        row = self.samples[index]
        folder = self.root / "episodes" / row["episode_id"]
        complete = json.loads((folder / "complete.json").read_text())
        start, end = row["frame_start"], row["frame_end"]
        arrays = {key: [] for key in ["keypoints", "scores", "frame_index", "time_s"]}
        for chunk in complete["chunks"]:
            if chunk["end"] <= start or chunk["start"] >= end:
                continue
            with np.load(folder / chunk["file"], allow_pickle=False) as data:
                take = (data["frame_index"] >= start) & (data["frame_index"] < end)
                for key, parts in arrays.items():
                    parts.append(data[key][take])
        if not arrays["frame_index"]:
            raise ValueError(f"No coordinates for {row['id']}")
        result = {key: np.concatenate(parts) for key, parts in arrays.items()}
        if not np.array_equal(result["frame_index"], np.arange(start, end)):
            raise ValueError(f"Missing or duplicated frames in {row['id']}")
        return {**result, "text": row["text"], "metadata": row}


def unisign_pose(sample, stride=1, max_frames=None):
    """Return the demo's lists of (1, 133, 2) xy and (1, 133) scores.

    Keep the full sequence by default. Optional sampling covers the entire story;
    it never takes just the first max_frames frames and drops the ending.
    """
    if not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if max_frames is not None and (not isinstance(max_frames, int) or max_frames < 2):
        raise ValueError("max_frames must be at least 2")
    count = len(sample["keypoints"])
    if not count:
        raise ValueError("Empty sequence")
    indices = np.unique(np.r_[np.arange(0, count, stride), count - 1])
    if max_frames is not None and len(indices) > max_frames:
        indices = indices[np.linspace(0, len(indices) - 1, max_frames).round().astype(int)]
    xy = sample["keypoints"][indices].astype(np.float32, copy=True)
    scores = sample["scores"][indices].astype(np.float32, copy=True)
    valid = np.isfinite(xy).all(axis=-1) & np.isfinite(scores)
    xy[~valid] = 0
    scores[~valid] = 0
    return {"keypoints": [p[None] for p in xy], "scores": [p[None] for p in scores]}


def make_unisign_dataset(root, split, upstream, *, stride=1, max_frames=None):
    """Pass Uni-Sign's imported datasets module; uses its own preprocessing/collate."""

    class UniSignERRDataset(upstream.Base_Dataset):
        def __init__(self):
            super().__init__()
            self.data = ERRDataset(root, split)
            self.rgb_support = False

        def __len__(self):
            return len(self.data)

        def __getitem__(self, index):
            sample = self.data[index]
            pose = unisign_pose(sample, stride, max_frames)
            parts = upstream.load_part_kp(pose["keypoints"], pose["scores"], force_ok=True)
            return sample["metadata"]["id"], parts, sample["text"], "", {}

    return UniSignERRDataset()


def export_unisign(root, output):
    """Optional full-sequence pickles and split labels for a custom Uni-Sign loader."""
    output = Path(output)
    poses = output / "poses"
    poses.mkdir(parents=True, exist_ok=True)
    dataset = ERRDataset(root)
    labels = {}
    for sample in dataset:
        name = sample["metadata"]["id"]
        with (poses / f"{name}.pkl").open("wb") as f:
            pickle.dump(unisign_pose(sample), f, protocol=pickle.HIGHEST_PROTOCOL)
        labels[name] = {
            "name": name,
            "video_path": f"{name}.mp4",
            "text": sample["text"],
        }
    splits = json.loads((Path(root) / "splits.json").read_text())
    for split, ids in splits["samples"].items():
        (output / f"{split}.json").write_text(
            json.dumps({name: labels[name] for name in ids}, ensure_ascii=False, indent=2)
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export ERR poses to Uni-Sign demo-format pickles")
    parser.add_argument("root")
    parser.add_argument("output")
    args = parser.parse_args()
    export_unisign(args.root, args.output)
