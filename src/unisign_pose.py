"""Uni-Sign's pose preprocessing without its DeepSpeed/decord imports.

Mirrors ``load_part_kp`` and ``crop_scale`` in Uni-Sign's ``datasets.py`` (pose-only path),
vectorised with numpy. ``tests/test_unisign_pose.py`` checks the behaviour; compare against
upstream again if Uni-Sign changes its preprocessing.
"""

import numpy as np

THRESHOLD = 0.3
BODY = [0, *range(3, 11)]  # nose, ears, shoulders, elbows, wrists (COCO-WholeBody)
LEFT_HAND = list(range(91, 112))
RIGHT_HAND = list(range(112, 133))
FACE = [*range(23, 40, 2), *range(83, 91), 53]  # jaw, mouth, nose tip (last = root)
PARTS = ("body", "left", "right", "face_all")


def crop_scale(motion, thr=THRESHOLD):
    """Normalise (T, V, 3) body points into [-1, 1] using one box for the whole clip."""
    valid = motion[motion[..., 2] > thr][:, :2]
    if len(valid) < 4:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    (xmin, ymin), (xmax, ymax) = valid.min(axis=0), valid.max(axis=0)
    scale = float(max(xmax - xmin, ymax - ymin))
    if scale == 0:
        return np.zeros(motion.shape, dtype=np.float32), 0.0
    offset = np.array([(xmin + xmax - scale) / 2, (ymin + ymax - scale) / 2])
    result = motion.astype(np.float32, copy=True)
    result[..., :2] = ((motion[..., :2] - offset) / scale - 0.5) * 2
    result = np.clip(result, -1, 1)
    result[result[..., 2] <= thr] = 0
    return result, scale


def part_features(keypoints, scores, thr=THRESHOLD):
    """Split (T, 133, 2) points and (T, 133) scores into Uni-Sign's four (T, V, 3) parts."""
    keypoints = np.asarray(keypoints, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if keypoints.ndim != 3 or keypoints.shape[1:] != (133, 2):
        raise ValueError(f"Expected (T, 133, 2) keypoints, got {keypoints.shape}")
    if scores.shape != keypoints.shape[:2]:
        raise ValueError("Scores must have shape (T, 133)")

    def with_scores(index, root=None):
        xy = keypoints[:, index]
        if root is not None:
            xy = xy - keypoints[:, [root]]
        return np.concatenate([xy, scores[:, index, None]], axis=-1)

    body, scale = crop_scale(with_scores(BODY), thr)
    parts = {"body": body}
    for name, index, root in [
        ("left", LEFT_HAND, LEFT_HAND[0]),
        ("right", RIGHT_HAND, RIGHT_HAND[0]),
        ("face_all", FACE, FACE[-1]),
    ]:
        result = with_scores(index, root)
        if scale == 0:
            result = np.zeros(result.shape, dtype=np.float32)
        else:
            result[..., :2] /= scale
            result = np.clip(result, -1, 1)
            result[result[..., 2] <= thr] = 0
        parts[name] = result.astype(np.float32)
    return parts


def sample_frames(count, stride=1, max_frames=None, offset=0):
    """Frame indices covering the whole clip: every ``stride``-th frame, then evenly thinned."""
    if count < 1:
        raise ValueError("Empty sequence")
    if stride < 1 or not 0 <= offset < stride:
        raise ValueError("Need stride >= 1 and 0 <= offset < stride")
    offset = min(offset, count - 1)
    indices = np.unique(np.r_[np.arange(offset, count, stride), count - 1])
    if max_frames is not None and len(indices) > max_frames:
        indices = indices[np.linspace(0, len(indices) - 1, max_frames).round().astype(int)]
    return indices


def pad_batch(part_dicts):
    """Pad parts by repeating the last frame, like Uni-Sign's collate_fn. Returns numpy arrays."""
    lengths = np.array([len(p["body"]) for p in part_dicts])
    longest = int(lengths.max())
    batch = {}
    for name in PARTS:
        padded = []
        for parts in part_dicts:
            x = parts[name]
            if len(x) < longest:
                x = np.concatenate([x, np.repeat(x[-1:], longest - len(x), axis=0)])
            padded.append(x)
        batch[name] = np.stack(padded)
    batch["attention_mask"] = (np.arange(longest)[None] < lengths[:, None]).astype(np.int64)
    return batch, lengths
