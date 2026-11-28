import unittest

import numpy as np

from src.unisign_pose import FACE, pad_batch, part_features, sample_frames


class UniSignPoseChecks(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.kp = rng.uniform(0, 1, (6, 133, 2)).astype(np.float32)
        self.sc = rng.uniform(0.5, 1, (6, 133)).astype(np.float32)

    def test_part_shapes_and_range(self):
        parts = part_features(self.kp, self.sc)
        shapes = {name: x.shape for name, x in parts.items()}
        self.assertEqual(
            shapes,
            {"body": (6, 9, 3), "left": (6, 21, 3), "right": (6, 21, 3), "face_all": (6, 18, 3)},
        )
        for x in parts.values():
            self.assertTrue((np.abs(x) <= 1).all())
        # Hands are wrist-relative and the face is relative to its last point.
        np.testing.assert_allclose(parts["left"][:, 0, :2], 0)
        self.assertEqual(FACE[-1], 53)
        np.testing.assert_allclose(parts["face_all"][:, -1, :2], 0)

    def test_scale_invariance(self):
        a = part_features(self.kp, self.sc)
        b = part_features(self.kp * 0.5 + 0.2, self.sc)
        for name in a:
            np.testing.assert_allclose(a[name], b[name], atol=1e-5)

    def test_low_confidence_points_are_zeroed(self):
        sc = self.sc.copy()
        sc[:, 100] = 0.1
        parts = part_features(self.kp, sc)
        np.testing.assert_array_equal(parts["left"][:, 100 - 91], 0)
        sc[:] = 0.1
        for x in part_features(self.kp, sc).values():
            np.testing.assert_array_equal(x, 0)

    def test_sampling_covers_whole_clip(self):
        np.testing.assert_array_equal(sample_frames(7, stride=2), [0, 2, 4, 6])
        np.testing.assert_array_equal(sample_frames(7, stride=2, offset=1), [1, 3, 5, 6])
        idx = sample_frames(1000, stride=2, max_frames=100)
        self.assertEqual(len(idx), 100)
        self.assertEqual((idx[0], idx[-1]), (0, 999))
        np.testing.assert_array_equal(sample_frames(1, stride=3, offset=2), [0])

    def test_padding_repeats_last_frame(self):
        short = part_features(self.kp[:2], self.sc[:2])
        long = part_features(self.kp, self.sc)
        batch, lengths = pad_batch([short, long])
        np.testing.assert_array_equal(lengths, [2, 6])
        np.testing.assert_array_equal(batch["attention_mask"][0], [1, 1, 0, 0, 0, 0])
        np.testing.assert_array_equal(batch["body"][0, 5], short["body"][1])


if __name__ == "__main__":
    unittest.main()
