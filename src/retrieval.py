"""Pose-only nearest-neighbour retrieval. No text is used to calculate distances."""

import numpy as np

BODY_NAMES = [
    "nose",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]


def pose_sequence(data):
    """Shoulder-centred, shoulder-width-scaled body and hand positions."""
    names = {str(name): i for i, name in enumerate(data["pose_names"])}
    body = np.asarray(data["pose"], dtype=np.float32)
    left, right = body[:, names["left_shoulder"]], body[:, names["right_shoulder"]]
    centre = (left + right) / 2
    scale = float(np.median(np.linalg.norm(left - right, axis=1)))
    if not np.isfinite(scale) or scale < 1e-6:
        raise ValueError("Invalid shoulder width")
    parts = [
        body[:, [names[n] for n in BODY_NAMES]],
        np.asarray(data["left_hand"]),
        np.asarray(data["right_hand"]),
    ]
    if any(len(p) != len(body) for p in parts) or not len(body):
        raise ValueError("Empty or inconsistent pose sequence")
    # Equal total weight for body, left hand and right hand despite different point counts.
    features = np.concatenate(
        [
            ((p - centre[:, None, :]) / scale).reshape(len(body), -1) / np.sqrt(p.shape[1] * 3)
            for p in parts
        ],
        axis=1,
    )
    if not np.isfinite(features).all():
        raise ValueError("Non-finite coordinates need review before retrieval")
    return features.astype(np.float32)


def resample(sequence, frames):
    if frames < 2 or len(sequence) < 1:
        raise ValueError("Need at least two output frames and one input frame")
    old = np.linspace(0, 1, len(sequence))
    new = np.linspace(0, 1, frames)
    return np.stack(
        [np.interp(new, old, sequence[:, i]) for i in range(sequence.shape[1])], axis=1
    ).astype(np.float32)


def descriptor(sequence, frames=32, method="sequence"):
    if method == "mean":
        return sequence.mean(axis=0)
    if method != "sequence":
        raise ValueError(f"Unknown method: {method}")
    return resample(sequence, frames).reshape(-1)


def nearest_neighbours(query, candidates):
    """Return training-row indices and mean squared distances; ties use first row."""
    query, candidates = np.asarray(query), np.asarray(candidates)
    if query.ndim != 2 or candidates.ndim != 2 or not len(candidates):
        raise ValueError("Expected feature matrices and nonempty candidates")
    if query.shape[1] != candidates.shape[1]:
        raise ValueError("Feature dimensions differ")
    indices, distances = [], []
    for vector in query:
        d = np.mean((candidates - vector) ** 2, axis=1)
        best = int(np.argmin(d))
        indices.append(best)
        distances.append(float(d[best]))
    return np.asarray(indices, dtype=int), np.asarray(distances)


def evaluate(predictions, references):
    from sacrebleu.metrics import BLEU, CHRF

    if len(predictions) != len(references) or not predictions:
        raise ValueError("Predictions and references must have equal, nonzero length")
    chrf = CHRF(word_order=0)
    bleu = BLEU(tokenize="13a")
    scores = {
        "chrF": chrf.corpus_score(predictions, [references]).score,
        "BLEU": bleu.corpus_score(predictions, [references]).score,
    }
    signatures = {"chrF": str(chrf.get_signature()), "BLEU": str(bleu.get_signature())}
    return scores, signatures
