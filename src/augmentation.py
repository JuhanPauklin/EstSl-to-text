"""Label-preserving augmentations for pose sequences."""

import numpy as np


def temporal_speed_augment(keypoints, scores, speed_factor):
    """Resample a pose sequence in time while retaining its endpoints.

    A factor greater than 1 speeds the sequence up; a factor below 1 slows it
    down. Coordinates and confidence scores are linearly interpolated together.
    """
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (133, 2):
        raise ValueError(f"Expected keypoints shaped (T, 133, 2), got {keypoints.shape}")
    if scores.shape != keypoints.shape[:2]:
        raise ValueError(f"Expected scores shaped {keypoints.shape[:2]}, got {scores.shape}")
    if not np.isfinite(speed_factor) or speed_factor <= 0:
        raise ValueError("speed_factor must be a finite positive number")

    frame_count = len(keypoints)
    if frame_count == 0:
        raise ValueError("Cannot augment an empty pose sequence")
    if frame_count == 1 or speed_factor == 1:
        return keypoints.copy(), scores.copy()

    new_count = max(2, round((frame_count - 1) / speed_factor) + 1)
    positions = np.linspace(0, frame_count - 1, new_count, dtype=np.float32)
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, frame_count - 1)
    weight = positions - lower

    keypoint_weight = weight[:, None, None]
    score_weight = weight[:, None]
    augmented_keypoints = (
        keypoints[lower] * (1 - keypoint_weight) + keypoints[upper] * keypoint_weight
    )
    augmented_scores = scores[lower] * (1 - score_weight) + scores[upper] * score_weight
    return augmented_keypoints.astype(np.float32), augmented_scores.astype(np.float32)
