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
        sample[3]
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

def get_hand_trajectories(angle_samples, fps):
    """Return smoothed hand midpoint X/Y coordinates."""

    radius = max(1, round(fps * 0.08))

    hand_x = smooth_signal(
        [s[5][0] if s[5] is not None else None for s in angle_samples],
        radius,
    )
    hand_y = smooth_signal(
        [s[5][1] if s[5] is not None else None for s in angle_samples],
        radius,
    )

    return hand_x, hand_y


def sustained_direction(
    values,
    start,
    direction,
    window,
    min_change=2.0,
):
    """
    Find the first sustained directional movement.

    direction = 1: increasing values
    direction = -1: decreasing values

    Checks total movement across a window rather than
    relying on individual frame-to-frame changes.
    """

    for index in range(start, len(values) - window):

        first = values[index]
        last = values[index + window]

        if first is None or last is None:
            continue

        change = direction * (last - first)

        if change >= min_change:
            # Check that most intermediate movements
            # are also in the expected direction.
            segment = values[index:index + window + 1]

            if any(v is None for v in segment):
                continue

            differences = np.diff(segment)

            consistent = np.mean(
                direction * differences >= -0.5
            )

            if consistent >= 0.65:
                return index

    return None


def detect_exit(hand_x, hand_y, catch_index, next_catch_index, fps):
    """
    Detect exit: backward hand movement stops and hands
    begin moving forward and upward.
    """

    window = max(2, round(fps * 0.10))

    # Find the leftmost hand position during the pull.
    candidates = [
        i
        for i in range(catch_index, next_catch_index)
        if hand_x[i] is not None
    ]

    if not candidates:
        return None

    backward_end = min(candidates, key=lambda i: hand_x[i])

    # Exit must occur near the backward endpoint.
    search_start = max(catch_index, backward_end - window)
    search_end = min(next_catch_index - window, backward_end + window)

    for index in range(search_start, search_end + 1):

        if index + window >= next_catch_index:
            break

        horizontal = sustained_direction(
            hand_x,
            index,
            direction=1,
            window=window,
            min_change=3.0,
        )

        vertical = sustained_direction(
            hand_y,
            index,
            direction=-1,
            window=window,
            min_change=3.0,
        )

        if horizontal == index and vertical == index:
            return index

    # If the combined movement cue is not visible,
    # use the smoothed backward reversal as a fallback.
    return backward_end


def detect_setup(hand_x, exit_index, next_catch_index, fps):
    """
    Detect setup as the forwardmost hand position during recovery,
    before the next catch.
    """

    minimum_gap = max(2, round(fps * 0.08))

    start = exit_index + minimum_gap
    end = next_catch_index - minimum_gap

    if start >= end:
        return None

    candidates = [
        i
        for i in range(start, end)
        if hand_x[i] is not None
    ]

    if not candidates:
        return None

    # Hands move right during recovery.
    # Their forwardmost position approximates setup.
    return max(candidates, key=lambda i: hand_x[i])


def select_stroke_moments(angle_samples, fps):
    """
    Return detected Catch, Exit and Setup indices.

    Each interval between consecutive catches represents
    one complete stroke.
    """

    catch_indices = detect_catches(angle_samples, fps)

    if len(catch_indices) < 2:
        raise RuntimeError(
            "Could not detect at least two catches."
        )

    hand_x, hand_y = get_hand_trajectories(angle_samples, fps)

    intervals = []

    for catch_index, next_catch_index in zip(
        catch_indices,
        catch_indices[1:],
    ):

        exit_index = detect_exit(
            hand_x,
            hand_y,
            catch_index,
            next_catch_index,
            fps,
        )

        if exit_index is None:
            continue

        setup_index = detect_setup(
            hand_x,
            exit_index,
            next_catch_index,
            fps,
        )

        if setup_index is None:
            continue

        # Ensure the events occur in the correct order.
        if not (
            catch_index < exit_index < setup_index < next_catch_index
        ):
            continue

        intervals.append({
            "catch": catch_index,
            "exit": exit_index,
            "setup": setup_index,
            "next_catch": next_catch_index,
        })

    if not intervals:
        raise RuntimeError(
            "Could not identify valid stroke phase boundaries."
        )

    return intervals
