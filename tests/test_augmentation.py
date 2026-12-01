import unittest

import numpy as np

from src.augmentation import temporal_speed_augment


class TemporalSpeedAugmentationChecks(unittest.TestCase):
    def setUp(self):
        timeline = np.arange(5, dtype=np.float32)
        self.keypoints = np.broadcast_to(timeline[:, None, None], (5, 133, 2)).copy()
        self.scores = np.broadcast_to(timeline[:, None], (5, 133)).copy()

    def test_speed_up_shortens_sequence_and_preserves_endpoints(self):
        keypoints, scores = temporal_speed_augment(self.keypoints, self.scores, 2.0)

        self.assertEqual(keypoints.shape, (3, 133, 2))
        self.assertEqual(scores.shape, (3, 133))
        np.testing.assert_array_equal(keypoints[:, 0, 0], [0, 2, 4])
        np.testing.assert_array_equal(scores[:, 0], [0, 2, 4])

    def test_slow_down_interpolates_sequence_and_preserves_endpoints(self):
        keypoints, scores = temporal_speed_augment(self.keypoints, self.scores, 0.5)

        self.assertEqual(keypoints.shape, (9, 133, 2))
        self.assertEqual(scores.shape, (9, 133))
        np.testing.assert_allclose(keypoints[:, 0, 0], np.arange(9) / 2)
        np.testing.assert_allclose(scores[:, 0], np.arange(9) / 2)

    def test_unit_speed_returns_independent_copy(self):
        keypoints, scores = temporal_speed_augment(self.keypoints, self.scores, 1.0)

        np.testing.assert_array_equal(keypoints, self.keypoints)
        np.testing.assert_array_equal(scores, self.scores)
        self.assertFalse(np.shares_memory(keypoints, self.keypoints))
        self.assertFalse(np.shares_memory(scores, self.scores))

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "finite positive"):
            temporal_speed_augment(self.keypoints, self.scores, 0)
        with self.assertRaisesRegex(ValueError, "scores shaped"):
            temporal_speed_augment(self.keypoints, self.scores[:-1], 1.1)


if __name__ == "__main__":
    unittest.main()
