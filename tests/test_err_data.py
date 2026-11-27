import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.err_data import ERRDataset, unisign_pose


class ERRDataChecks(unittest.TestCase):
    def test_story_crosses_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "episodes" / "e"
            folder.mkdir(parents=True)
            chunks = []
            for start, end in [(0, 4), (4, 8)]:
                path = f"{start}.npz"
                np.savez(
                    folder / path,
                    keypoints=np.ones((end - start, 133, 2)),
                    scores=np.ones((end - start, 133)),
                    frame_index=np.arange(start, end),
                    time_s=np.arange(start, end) / 25,
                )
                chunks.append({"file": path, "start": start, "end": end})
            (folder / "complete.json").write_text(json.dumps({"chunks": chunks}))
            (root / "samples.jsonl").write_text(
                json.dumps(
                    {
                        "id": "story",
                        "episode_id": "e",
                        "frame_start": 2,
                        "frame_end": 7,
                        "text": "Tere!",
                    }
                )
                + "\n"
            )
            (root / "splits.json").write_text(
                json.dumps({"samples": {"train": ["story"], "test": []}})
            )
            sample = ERRDataset(root, "train")[0]
            np.testing.assert_array_equal(sample["frame_index"], np.arange(2, 7))
            self.assertEqual(len(ERRDataset(root, "test")), 0)
            # A damaged checkpoint must not silently produce a shorter story.
            (folder / "complete.json").write_text(json.dumps({"chunks": chunks[:1]}))
            with self.assertRaises(ValueError):
                ERRDataset(root)[0]

    def test_missing_points_and_sampling(self):
        xy = np.ones((11, 133, 2), dtype=np.float32)
        xy[0, 4] = np.nan
        scores = np.ones((11, 133), dtype=np.float32)
        sample = {"keypoints": xy, "scores": scores}
        pose = unisign_pose(sample, stride=3, max_frames=3)
        self.assertEqual(len(pose["keypoints"]), 3)
        self.assertEqual(pose["keypoints"][0].shape, (1, 133, 2))
        self.assertEqual(pose["scores"][0][0, 4], 0)
        self.assertTrue(np.isfinite(pose["keypoints"]).all())
        self.assertTrue(np.isnan(xy[0, 4]).all())
        xy[:, 0, 0] = np.arange(11)
        pose = unisign_pose(sample, stride=3, max_frames=3)
        self.assertEqual(pose["keypoints"][0][0, 0, 0], 0)
        self.assertEqual(pose["keypoints"][-1][0, 0, 0], 10)


if __name__ == "__main__":
    unittest.main()
