"""Extract Uni-Sign-compatible poses from the indexed studio sentence videos."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.studio_data import build_studio_samples, normalize_wholebody_frame  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--unisign-dir",
        required=True,
        help="Uni-Sign checkout containing demo/rtmlib-main and demo/pose_extraction.py",
    )
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--split-manifest", type=Path, default=REPO / "splits/manifest.json")
    parser.add_argument("--output-dir", type=Path, default=REPO / "data/studio_unisign_v1")
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cuda")
    parser.add_argument(
        "--backend", choices=["opencv", "onnxruntime", "openvino"], default="onnxruntime"
    )
    parser.add_argument(
        "--mode", choices=["performance", "lightweight", "balanced"], default="lightweight"
    )
    parser.add_argument("--limit", type=int, help="Process only the first N samples (smoke test)")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def create_detector(unisign_dir, backend, device, mode):
    rtmlib_dir = Path(unisign_dir).expanduser().resolve() / "demo" / "rtmlib-main"
    if not rtmlib_dir.is_dir():
        raise FileNotFoundError(f"Uni-Sign RTMLib source not found: {rtmlib_dir}")
    sys.path.insert(0, str(rtmlib_dir))
    try:
        from rtmlib import Wholebody
    except ImportError as exc:
        raise RuntimeError(
            "Could not import RTMLib. Install Uni-Sign demo dependencies in this environment "
            "(see Uni-Sign/demo/README.md)."
        ) from exc
    return Wholebody(to_openpose=False, mode=mode, backend=backend, device=device)


def video_frames(video_path, cv2, detector):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Could not open video: {video_path}")

    points, scores = [], []
    frame_size = None
    try:
        frame_index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            height, width = frame.shape[:2]
            if frame_size is not None and frame_size != (width, height):
                raise ValueError(f"Video resolution changes during decoding: {video_path}")
            frame_size = (width, height)
            keypoints, confidence = detector(np.uint8(frame))
            xy, score = normalize_wholebody_frame(keypoints, confidence, width, height)
            points.append(xy)
            scores.append(score)
            frame_index += 1
    finally:
        capture.release()

    if not points or frame_size is None:
        raise ValueError(f"Video contains no decodable frames: {video_path}")
    return (
        np.stack(points).astype(np.float32, copy=False),
        np.stack(scores).astype(np.float32, copy=False),
        frame_size,
    )


def check_cached_pose(path, sample, video_path):
    stat = video_path.stat()
    with np.load(path, allow_pickle=False) as data:
        matches_source = (
            str(data["sample_id"].item()) == sample["id"]
            and str(data["source_video"].item()) == sample["video_file"]
            and int(data["source_size"].item()) == stat.st_size
            and int(data["source_mtime_ns"].item()) == stat.st_mtime_ns
            and np.isclose(float(data["fps"].item()), float(sample["fps"]))
        )
        if not matches_source:
            raise ValueError(f"Cached pose {path} is stale; rerun with --overwrite")
        if data["keypoints"].ndim != 3 or data["keypoints"].shape[1:] != (133, 2):
            raise ValueError(f"Invalid cached keypoint shape in {path}")
        if data["scores"].shape != data["keypoints"].shape[:2]:
            raise ValueError(f"Invalid cached score shape in {path}")
        if len(data["keypoints"]) != sample["frames"]:
            raise ValueError(
                f"Cached frame count mismatch for {sample['id']}: "
                f"{len(data['keypoints'])} != {sample['frames']}"
            )


def save_pose(path, sample, video_path, keypoints, scores, frame_size):
    stat = video_path.stat()
    width, height = frame_size
    frame_count = len(keypoints)
    if frame_count != sample["frames"]:
        raise ValueError(
            f"Video/annotation frame count mismatch for {sample['id']}: "
            f"decoded {frame_count}, annotation says {sample['frames']}. "
            "Check the video-to-annotation mapping before training."
        )
    if scores.shape != (frame_count, 133) or keypoints.shape != (frame_count, 133, 2):
        raise ValueError(f"Invalid extracted pose shapes for {sample['id']}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        np.savez_compressed(
            temp_path,
            keypoints=keypoints,
            scores=scores,
            frame_index=np.arange(frame_count, dtype=np.int64),
            time_s=np.arange(frame_count, dtype=np.float32) / float(sample["fps"]),
            sample_id=np.array(sample["id"]),
            source_video=np.array(sample["video_file"]),
            source_size=np.array(stat.st_size, dtype=np.int64),
            source_mtime_ns=np.array(stat.st_mtime_ns, dtype=np.int64),
            frame_width=np.array(width, dtype=np.int32),
            frame_height=np.array(height, dtype=np.int32),
            fps=np.array(sample["fps"], dtype=np.float32),
        )
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main():
    args = parse_args()
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required to decode videos (install opencv-python-headless)."
        ) from exc

    samples = build_studio_samples(args.data_root, args.split_manifest)
    if args.limit is not None:
        samples = samples[: args.limit]
    if not samples:
        raise ValueError("No studio samples selected")

    detector = create_detector(args.unisign_dir, args.backend, args.device, args.mode)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    completed = []
    for index, sample in enumerate(samples, start=1):
        video_path = args.data_root / sample["video_file"]
        pose_path = args.output_dir / sample["pose_file"]
        if pose_path.exists() and not args.overwrite:
            check_cached_pose(pose_path, sample, video_path)
            print(f"[{index}/{len(samples)}] cached {sample['id']}")
        else:
            keypoints, scores, frame_size = video_frames(video_path, cv2, detector)
            save_pose(pose_path, sample, video_path, keypoints, scores, frame_size)
            print(f"[{index}/{len(samples)}] extracted {sample['id']} ({len(keypoints)} frames)")
        completed.append(sample)

    samples_path = args.output_dir / "samples.jsonl"
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=args.output_dir, suffix=".jsonl", delete=False
    ) as temp:
        temp_path = Path(temp.name)
        for sample in completed:
            temp.write(json.dumps(sample, ensure_ascii=False) + "\n")
    try:
        temp_path.replace(samples_path)
    finally:
        temp_path.unlink(missing_ok=True)
    print(f"Wrote {len(completed)} sample records to {samples_path}")


if __name__ == "__main__":
    main()
