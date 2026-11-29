import numpy as np

def smooth_signal(values, radius=2):
    """Remove isolated spikes using a centered rolling median."""

    filtered = []

    for i, value in enumerate(values):
        if value is None or not np.isfinite(value):
            filtered.append(None)
            continue

        start = max(0, i - radius)
        end = min(len(values), i + radius + 1)

        neighbors = [
            v for v in values[start:end]
            if v is not None and np.isfinite(v)
        ]

        filtered.append(
            float(np.median(neighbors)) if neighbors else None
        )

    return filtered

def detect_catches(angle_samples, fps):
    """Find prominent local maxima in torso lean to mark successive catches."""
    torso_angles = [
        sample["torso_lean_degrees_forward_positive"]
        for sample in angle_samples
    ]
    smoothed_angles = smooth_signal(torso_angles, max(1, round(fps * 0.08)))
    prominence_window = max(2, round(fps * 0.35))
    minimum_spacing = max(1, round(fps * 0.6))
    candidates = []

    for index in range(1, len(smoothed_angles) - 1):
        angle = smoothed_angles[index]
        if angle is None:
            continue

        previous = smoothed_angles[index - 1]
        following = smoothed_angles[index + 1]
        if previous is None or following is None or angle < previous or angle < following:
            continue

        left_values = [
            value for value in smoothed_angles[max(0, index - prominence_window):index]
            if value is not None
        ]
        right_values = [
            value for value in smoothed_angles[index + 1:index + prominence_window + 1]
            if value is not None
        ]
        if not left_values or not right_values:
            continue

        prominence = angle - max(min(left_values), min(right_values))
        if prominence >= 6:
            candidates.append((index, angle))

    # When two neighboring frames both look like a peak, retain the stronger
    # one. The spacing prevents small tracking wiggles becoming extra strokes.
    selected = []
    for index, angle in sorted(candidates, key=lambda candidate: candidate[1], reverse=True):
        if all(abs(index - kept_index) >= minimum_spacing for kept_index in selected):
            selected.append(index)
    return sorted(selected)


FEATURE_COLUMNS = [
    "left_elbow_degrees",
    "right_elbow_degrees",
    "head_down_angle_degrees",
    "head_relative_to_torso_degrees",
    "torso_lean_degrees_forward_positive",
    "left_upper_arm_angle_degrees",
    "left_forearm_angle_degrees",
    "right_upper_arm_angle_degrees",
    "right_forearm_angle_degrees",
    "hand_line_angle_degrees_down_to_image_right",
    "right_wrist_hip_offset_torso_ratio",
    "hands_to_hip_distance_torso_ratio",
]
