import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.extract_studio_poses import check_cached_pose, save_pose
from src.studio_data import StudioDataset, build_studio_samples, normalize_wholebody_frame


class StudioDataChecks(unittest.TestCase):
    def test_studio_dataset_filters_split_and_loads_training_example(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "poses").mkdir()
            np.savez_compressed(
                root / "poses" / "train.npz",
                keypoints=np.ones((2, 133, 2), dtype=np.float32),
                scores=np.ones((2, 133), dtype=np.float32),
            )
            rows = [
                {
                    "id": "train_1",
                    "split": "train",
                    "pose_file": "poses/train.npz",
                    "frames": 2,
                    "text": "Tere!",
                },
                {
                    "id": "val_1",
                    "split": "val",
                    "pose_file": "poses/not-loaded.npz",
                    "frames": 2,
                    "text": "Head aega!",
                },
            ]
            manifest = root / "samples.jsonl"
            manifest.write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
            )

            dataset = StudioDataset(root, "train")
            sample = dataset[0]

            self.assertEqual(len(dataset), 1)
            self.assertEqual(sample["metadata"]["id"], "train_1")
            self.assertEqual(sample["text"], "Tere!")
            self.assertEqual(sample["keypoints"].shape, (2, 133, 2))
            self.assertEqual(sample["scores"].shape, (2, 133))
            self.assertEqual(len(StudioDataset(root, "val")), 1)

    def test_studio_dataset_rejects_pose_frame_count_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "poses").mkdir()
            np.savez_compressed(
                root / "poses" / "sample.npz",
                keypoints=np.ones((2, 133, 2), dtype=np.float32),
                scores=np.ones((2, 133), dtype=np.float32),
            )
            manifest = root / "samples.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "sample",
                        "split": "train",
                        "pose_file": "poses/sample.npz",
                        "frames": 3,
                        "text": "Tere!",
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "Frame count mismatch"):
                StudioDataset(root, "train")[0]

    def test_build_studio_samples_uses_sentence_clip_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            annotation_dir = root / "sentences" / "recording" / "sentence_001"
            annotation_dir.mkdir(parents=True)
            (root / "video").mkdir()
            (root / "video" / "recording_0.mp4").touch()
            annotation = {
                "id": "sentence_001",
                "video": "recording",
                "index": 1,
                "first_frame": 12,
                "last_frame": 14,
                "frames": 3,
                "fps": 25,
                "text": "Tere!",
            }
            (annotation_dir / "sentence_001_sentence.json").write_text(json.dumps(annotation))
            split_path = root / "manifest.json"
            split_path.write_text(
                json.dumps(
                    {
                        "clips": [
                            {"id": "sentence_001", "split": "train", "text_group": "tere!"}
                        ]
                    }
                )
            )

            sample = build_studio_samples(root, split_path)[0]
            self.assertEqual(sample["video_file"], "video/recording_0.mp4")
            self.assertEqual(sample["pose_file"], "poses/sentence_001.npz")
            self.assertEqual(sample["split"], "train")
            self.assertEqual(sample["text"], "Tere!")

    def test_normalize_wholebody_frame_matches_unisign_format(self):
        keypoints = np.full((1, 133, 2), [50, 25], dtype=np.float32)
        scores = np.ones((1, 133), dtype=np.float32)
        keypoints[0, 0, 0] = np.nan

        xy, confidence = normalize_wholebody_frame(keypoints, scores, 100, 50)

        self.assertEqual(xy.shape, (133, 2))
        self.assertEqual(confidence.shape, (133,))
        np.testing.assert_array_equal(xy[1], [0.5, 0.5])
        np.testing.assert_array_equal(xy[0], [0, 0])
        self.assertEqual(confidence[0], 0)

    def test_normalize_empty_detection_returns_zeros(self):
        xy, confidence = normalize_wholebody_frame(
            np.empty((0, 133, 2), dtype=np.float32),
            np.empty((0, 133), dtype=np.float32),
            640,
            480,
        )
        np.testing.assert_array_equal(xy, np.zeros((133, 2), dtype=np.float32))
        np.testing.assert_array_equal(confidence, np.zeros(133, dtype=np.float32))

    def test_save_pose_writes_training_arrays_and_validates_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / "recording_0.mp4"
            video.touch()
            output = root / "poses" / "sentence_001.npz"
            sample = {
                "id": "sentence_001",
                "video_file": "video/recording_0.mp4",
                "frames": 2,
                "fps": 25,
            }
            keypoints = np.zeros((2, 133, 2), dtype=np.float32)
            scores = np.ones((2, 133), dtype=np.float32)

            save_pose(output, sample, video, keypoints, scores, (640, 480))
            check_cached_pose(output, sample, video)

            with np.load(output, allow_pickle=False) as archive:
                self.assertEqual(archive["keypoints"].shape, (2, 133, 2))
                self.assertEqual(archive["scores"].shape, (2, 133))
                np.testing.assert_array_equal(archive["frame_index"], [0, 1])
                np.testing.assert_allclose(archive["time_s"], [0, 0.04])


if __name__ == "__main__":
    unittest.main()
