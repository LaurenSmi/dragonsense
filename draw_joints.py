import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"
OUTPUT_VIDEO_PATH = BASE_DIR / "annotated_video.mp4"
VIDEO_PATH = BASE_DIR / "training_videos/fitnessWithJer_youtube_national.mp4"

MIN_VISIBILITY = 0.5
FORWARD_IMAGE_DIRECTION = 1  # The paddler in the input video faces right.
CAMERA_SIDE = "right"

SIDE_LANDMARKS = {
    "shoulder": 12,
    "hip": 24,
    "ear": 8,
}
    
ELBOW_LANDMARKS = {
    "left": (11, 13, 15),
    "right": (12, 14, 16),
}
SHOULDER_LANDMARKS = (11, 12)
HIP_LANDMARKS = (23, 24)
ELBOW_COLORS = {
    "left": (255, 80, 80),
    "right": (80, 160, 255),
}

TORSO_COLOR = (50, 180, 50)
STROKE_PHASES = ("Setup", "Catch", "Pull", "Exit", "Recovery")

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def calculate_joint_angle(point_a, vertex, point_b):
    """
    Calculate the included angle at vertex.
    Points must be (x, y) pixel coordinates.
    Returns an angle between 0 and 180 degrees.
    """
    if point_a is None or vertex is None or point_b is None:
        return None

    vector_a = np.asarray(point_a, dtype=float) - vertex
    vector_b = np.asarray(point_b, dtype=float) - vertex

    denominator = (
        np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    )

    if denominator < 1e-8:
        return None

    cosine = np.dot(vector_a, vector_b) / denominator

    return math.degrees(
        math.acos(float(np.clip(cosine, -1.0, 1.0)))
    )


def calculate_elbow_angle(shoulder, elbow, wrist, image_width, image_height):
    """Calculate the 2D projected elbow angle."""
    
    points = [shoulder, elbow, wrist]
    
    if any(p.visibility < MIN_VISIBILITY for p in points):
        return None

    def pixel_point(p):
        return np.array([
            p.x * image_width,
            p.y * image_height
        ])

    return calculate_joint_angle(
        pixel_point(shoulder),
        pixel_point(elbow),
        pixel_point(wrist)
    )


def visible_midpoint(landmarks, landmark_indices, image_width, image_height):
    """Calculate the midpoint of all required landmarks."""
    points = []

    for index in landmark_indices:
        landmark = landmarks[index]

        if landmark.visibility < MIN_VISIBILITY:
            return None

        points.append([
            landmark.x * image_width,
            landmark.y * image_height
        ])

    return np.mean(points, axis=0)

def calculate_torso_lean_angle(landmarks, image_width, image_height):
    """Return torso lean in degrees: forward positive, backward negative."""

    shoulder = visible_midpoint(
        landmarks,
        (SIDE_LANDMARKS["shoulder"],),
        image_width,
        image_height
    )

    hip = visible_midpoint(
        landmarks,
        (SIDE_LANDMARKS["hip"],),
        image_width,
        image_height
    )
    if shoulder is None or hip is None:
        return None, None, None

    delta_x = shoulder[0] - hip[0]
    delta_y = shoulder[1] - hip[1]

    angle = math.degrees(
        math.atan2(
            FORWARD_IMAGE_DIRECTION * delta_x,
            -delta_y
        )
    )

    return angle, shoulder, hip

def calculate_segment_angle(
    point_a,
    point_b,
    image_direction=FORWARD_IMAGE_DIRECTION,
):
    """
    Calculate the signed orientation of a segment relative
    to horizontal.

    Positive = slopes upward toward forward direction.
    Negative = slopes downward toward forward direction.

    Returns values approximately between -180 and 180.
    """

    if point_a is None or point_b is None:
        return None

    dx = image_direction * (point_b[0] - point_a[0])
    dy = point_b[1] - point_a[1]

    if math.hypot(dx, dy) < 1e-8:
        return None

    # Image y increases downward, so negate dy.
    return math.degrees(math.atan2(-dy, dx))



def calculate_arm_segment_angles(
    shoulder, elbow, wrist,
    image_width, image_height,
):
    """
    Calculate upper-arm and forearm orientations.

    Returns:
        upper_arm_angle
        forearm_angle
    """

    points = [shoulder, elbow, wrist]

    if any(p.visibility < MIN_VISIBILITY for p in points):
        return None, None

    def to_pixel(p):
        return np.array([
            p.x * image_width,
            p.y * image_height
        ])

    shoulder_xy = to_pixel(shoulder)
    elbow_xy = to_pixel(elbow)
    wrist_xy = to_pixel(wrist)

    upper_arm_angle = calculate_segment_angle(
        shoulder_xy, elbow_xy
    )

    forearm_angle = calculate_segment_angle(
        elbow_xy, wrist_xy
    )

    return upper_arm_angle, forearm_angle


def calculate_head_down_angle(landmarks, image_width, image_height):
    """Estimate head-down pitch from the right ear toward the nose."""    
    nose = landmarks[0]
    if nose.visibility < MIN_VISIBILITY:
        return None

    ear = landmarks[SIDE_LANDMARKS["ear"]]

    if ear.visibility < MIN_VISIBILITY:
        return None

    ear_x = ear.x * image_width
    ear_y = ear.y * image_height

    nose_x = nose.x * image_width
    nose_y = nose.y * image_height

    forward_dx = FORWARD_IMAGE_DIRECTION * (nose_x - ear_x)
    downward_dy = nose_y - ear_y

    if forward_dx < 1:
        return None

    return math.degrees(
        math.atan2(downward_dy, forward_dx)
    )

def calculate_head_relative_to_torso(
    landmarks, image_width, image_height
):
    """
    Calculate head/neck orientation relative to torso orientation.

    Uses:
        Hip midpoint -> Shoulder midpoint (torso)
        Shoulder midpoint -> Ear midpoint (head/neck)

    Returns signed relative angle in degrees.

    Positive/negative direction depends on the camera-facing
    convention. Zero means the two segments are aligned.
    """

    shoulder = visible_midpoint(
        landmarks, SHOULDER_LANDMARKS,
        image_width, image_height
    )

    hip = visible_midpoint(
        landmarks, HIP_LANDMARKS,
        image_width, image_height
    )

    ear = visible_midpoint(
        landmarks,
        (SIDE_LANDMARKS["ear"],),
        image_width,
        image_height
    )

    if shoulder is None or hip is None or ear is None:
        return None

    torso_angle = calculate_segment_angle(hip, shoulder)
    head_angle = calculate_segment_angle(shoulder, ear)

    if torso_angle is None or head_angle is None:
        return None

    difference = head_angle - torso_angle

    # Normalize to -180..180.
    return (difference + 180) % 360 - 180

def right_wrist_hip_offset(sample):
    """Return signed forward distance from right wrist to hip; negative is past."""
    right_wrist = sample[7]
    hip_point = sample[6]
    if right_wrist is None or hip_point is None:
        return None

    # The paddler faces right, so a wrist farther left than the hip midpoint
    # has crossed behind the hip during the backward pull.
    return FORWARD_IMAGE_DIRECTION * (right_wrist[0] - hip_point[0])

def calculate_neutral_reference(angle_samples, sample_indices=None):
    """
    Calculate a neutral reference angle from a selected
    set of frames.

    sample_indices should contain frames where the paddler
    is sitting in their normal upright starting position.
    """

    if sample_indices is None:
        sample_indices = range(min(30, len(angle_samples)))

    values = [
        angle_samples[i][3]
        for i in sample_indices
        if angle_samples[i][3] is not None
    ]

    if len(values) < 5:
        return None

    return float(np.median(values))

def normalize_angle(angle, neutral_reference):
    """Express an angle relative to a paddler's neutral posture."""

    if angle is None or neutral_reference is None:
        return None

    return angle - neutral_reference

def landmark_pixel_point(landmark, image_width, image_height):
    """Return one visible landmark as an (x, y) pixel point."""
    if landmark.visibility < MIN_VISIBILITY:
        return None
    return landmark.x * image_width, landmark.y * image_height     

def calculate_hand_line_angle(left_wrist, right_wrist):
    """Return hand-line slope in degrees; positive slopes down to image-right."""
    if left_wrist is None or right_wrist is None:
        return None

    # Sort endpoints by image x so the signed angle is independent of which
    # anatomical hand is on the left. This representation is -90..+90 degrees;
    # it is a side-view paddle/hand-line proxy, not a 0..180 joint angle.
    leftmost, rightmost = sorted((left_wrist, right_wrist), key=lambda point: point[0])
    delta_x = rightmost[0] - leftmost[0]
    if delta_x < 1:
        return None
    return math.degrees(math.atan2(rightmost[1] - leftmost[1], delta_x))

def get_top_hand_y(sample):
    """Return the higher (smaller image-y) visible wrist, if available."""
    wrist_points = [point for point in (sample[4], sample[7]) if point is not None]
    return min((point[1] for point in wrist_points), default=None)


def right_wrist_hip_offset(sample):
    """Return signed forward distance from right wrist to hip; negative is past."""
    right_wrist = sample[7]
    hip_point = sample[6]
    if right_wrist is None or hip_point is None:
        return None

    # The paddler faces right, so a wrist farther left than the hip midpoint
    # has crossed behind the hip during the backward pull.
    return FORWARD_IMAGE_DIRECTION * (right_wrist[0] - hip_point[0])


def hands_hip_distance_ratio(sample):
    """Return hand-midpoint to hip distance as a fraction of torso length."""
    hand_midpoint = sample[5]
    hip_midpoint = sample[6]
    torso_length = sample[10]
    if hand_midpoint is None or hip_midpoint is None or not torso_length:
        return None

    return math.hypot(
        hand_midpoint[0] - hip_midpoint[0],
        hand_midpoint[1] - hip_midpoint[1],
    ) / torso_length


def smooth_signal(values, radius=2):
    """
    Remove isolated spikes using a centered rolling median.

    Missing values remain missing.
    """

    filtered = []

    for i, value in enumerate(values):

        if value is None:
            filtered.append(None)
            continue

        start = max(0, i - radius)
        end = min(len(values), i + radius + 1)

        neighbors = [
            v for v in values[start:end]
            if v is not None
        ]

        filtered.append(
            float(np.median(neighbors))
            if neighbors else None
        )

    return filtered


def detect_catch_indices(angle_samples, fps):
    """Find prominent local maxima in torso lean to mark successive catches."""
    torso_angles = [sample[3] for sample in angle_samples]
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


def select_setup_index(angle_samples, start_index, catch_index, smoothed_left_wrist_y):
    """Pick a near-upright frame with the paddler's left hand held high."""
    candidates = [
        index
        for index in range(start_index, catch_index)
        if smoothed_left_wrist_y[index] is not None and angle_samples[index][3] is not None
    ]
    if not candidates:
        return None

    near_upright = [
        index for index in candidates if abs(angle_samples[index][3]) <= 15
    ]
    if near_upright:
        candidates = near_upright
        return min(candidates, key=lambda index: smoothed_left_wrist_y[index])

    # If the paddler never gets within 15 degrees of upright in this interval,
    # prefer the most upright available frame, breaking ties by hand height.
    return min(
        candidates,
        key=lambda index: (
            abs(angle_samples[index][3]),
            smoothed_left_wrist_y[index],
        ),
    )


def select_stroke_moments(angle_samples, fps):
    """Return ordered phase/frame pairs for each complete detected stroke."""
    catch_indices = detect_catch_indices(angle_samples, fps)
    if len(catch_indices) < 2:
        raise RuntimeError(
            "Could not detect at least two catches; no complete stroke can be captured."
        )

    smooth_radius = max(1, round(fps * 0.08))
    left_wrist_y = smooth_signal(
        [sample[4][1] if sample[4] is not None else None for sample in angle_samples],
        smooth_radius,
    )
    hand_x = smooth_signal(
        [sample[5][0] if sample[5] is not None else None for sample in angle_samples],
        smooth_radius,
    )
    hand_y = smooth_signal(
        [sample[5][1] if sample[5] is not None else None for sample in angle_samples],
        smooth_radius,
    )
    hip_points = [sample[6] for sample in angle_samples]
    stroke_intervals = []

    for catch_index, next_catch_index in zip(catch_indices, catch_indices[1:]):
        # Pull is the point after catch where the averaged hands come closest
        # to the hip midpoint.
        pull_candidates = [
            index
            for index in range(catch_index, next_catch_index)
            if hand_x[index] is not None and hip_points[index] is not None
        ]
        if not pull_candidates:
            continue

        pull_index = min(
            pull_candidates,
            key=lambda index: math.hypot(
                angle_samples[index][5][0] - hip_points[index][0],
                angle_samples[index][5][1] - hip_points[index][1],
            ),
        )

        # With the paddler facing right, the hands move left during the pull.
        # Their leftmost position is the end of backward travel.
        backward_candidates = [
            index for index in range(pull_index, next_catch_index)
            if hand_x[index] is not None
        ]
        if not backward_candidates:
            continue
        backward_end = min(backward_candidates, key=lambda index: hand_x[index])

        # Exit is the first point after backward travel stops where the hands
        # also begin rising (image y decreases). Fall back to the reversal
        # point if visibility or motion makes that combined cue unavailable.
        exit_index = backward_end
        for index in range(backward_end + 2, next_catch_index):
            if (
                hand_x[index] is not None
                and hand_x[index - 2] is not None
                and hand_y[index] is not None
                and hand_y[index - 2] is not None
                and hand_x[index] >= hand_x[index - 2] - 3
                and hand_y[index] <= hand_y[index - 2] - 3
            ):
                exit_index = index
                break

        forward_candidates = [
            index for index in range(backward_end, next_catch_index)
            if hand_x[index] is not None
        ]
        if forward_candidates:
            forward_end = max(forward_candidates, key=lambda index: hand_x[index])
            halfway_x = (hand_x[backward_end] + hand_x[forward_end]) / 2
            recovery_index = next(
                (
                    index for index in range(exit_index, forward_end + 1)
                    if hand_x[index] is not None and hand_x[index] >= halfway_x
                ),
                (exit_index + forward_end) // 2,
            )
        else:
            recovery_index = (exit_index + next_catch_index) // 2

        stroke_intervals.append({
            "catch": catch_index,
            "next_catch": next_catch_index,
            "pull": pull_index,
            "exit": exit_index,
            "recovery": recovery_index,
        })

    if not stroke_intervals:
        raise RuntimeError("Could not identify hands and hips for any complete stroke.")

    moments = []
    for cycle_index, interval in enumerate(stroke_intervals, start=1):
        if cycle_index == 1:
            setup_start = 0
        else:
            previous_recovery = stroke_intervals[cycle_index - 2]["recovery"]
            setup_start = previous_recovery + max(1, round(fps * 0.08))
        setup_index = select_setup_index(
            angle_samples, setup_start, interval["catch"], left_wrist_y
        )
        if setup_index is not None:
            moments.append((cycle_index, "Setup", setup_index))
        moments.extend([
            (cycle_index, "Catch", interval["catch"]),
            (cycle_index, "Pull", interval["pull"]),
            (cycle_index, "Exit", interval["exit"]),
            (cycle_index, "Recovery", interval["recovery"]),
        ])

    return moments

def draw_landmarks_on_image(rgb_image, detection_result):
    annotated_image = np.copy(rgb_image)
    image_height, image_width = annotated_image.shape[:2]
    pose_landmark_style = vision.drawing_styles.get_default_pose_landmarks_style()
    pose_connection_style = vision.drawing_utils.DrawingSpec(color=(0, 255, 0), thickness=2)

    for pose_landmarks in detection_result.pose_landmarks:
        vision.drawing_utils.draw_landmarks(
            image=annotated_image,
            landmark_list=pose_landmarks,
            connections=vision.PoseLandmarksConnections.POSE_LANDMARKS,
            landmark_drawing_spec=pose_landmark_style,
            connection_drawing_spec=pose_connection_style,
        )

        torso_angle, shoulder_midpoint, hip_midpoint = calculate_torso_lean_angle(
            pose_landmarks, image_width, image_height
        )
        if torso_angle is not None:
            shoulder_point = tuple(np.rint(shoulder_midpoint).astype(int))
            hip_point = tuple(np.rint(hip_midpoint).astype(int))
            cv2.line(
                annotated_image, hip_point, shoulder_point, TORSO_COLOR, 3, cv2.LINE_AA
            )
            cv2.putText(
                annotated_image,
                f"Torso lean: {torso_angle:+.1f} deg",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                TORSO_COLOR,
                2,
                cv2.LINE_AA,
            )

        for side, (shoulder_index, elbow_index, wrist_index) in ELBOW_LANDMARKS.items():
            shoulder = pose_landmarks[shoulder_index]
            elbow = pose_landmarks[elbow_index]
            wrist = pose_landmarks[wrist_index]
            angle = calculate_elbow_angle(
                shoulder, elbow, wrist, image_width, image_height
            )
            if angle is None:
                continue

            elbow_point = (int(elbow.x * image_width), int(elbow.y * image_height))
            cv2.circle(annotated_image, elbow_point, 8, ELBOW_COLORS[side], -1)
            cv2.putText(
                annotated_image,
                f"{side.title()} elbow: {angle:.1f} deg",
                (elbow_point[0] + 10, elbow_point[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                ELBOW_COLORS[side],
                2,
                cv2.LINE_AA,
            )

        left_elbow_angle = calculate_elbow_angle(
            pose_landmarks[11], pose_landmarks[13], pose_landmarks[15],
            image_width, image_height,
        )
        right_elbow_angle = calculate_elbow_angle(
            pose_landmarks[12], pose_landmarks[14], pose_landmarks[16],
            image_width, image_height,
        )
        head_down_angle = calculate_head_down_angle(
            pose_landmarks, image_width, image_height
        )
        left_wrist = landmark_pixel_point(
            pose_landmarks[15], image_width, image_height
        )
        right_wrist = landmark_pixel_point(
            pose_landmarks[16], image_width, image_height
        )
        hand_midpoint = (
            tuple(np.mean([point for point in (left_wrist, right_wrist) if point is not None], axis=0))
            if left_wrist is not None or right_wrist is not None
            else None
        )
        hand_line_angle = calculate_hand_line_angle(left_wrist, right_wrist)
        eye_midpoint = visible_midpoint(
            pose_landmarks, (2, 5), image_width, image_height
        )
        wrist_candidates = [
            (side, point)
            for side, point in (("Left", left_wrist), ("Right", right_wrist))
            if point is not None
        ]
        if wrist_candidates:
            bottom_side, _ = max(wrist_candidates, key=lambda item: item[1][1])
            bottom_arm_angle = (
                left_elbow_angle if bottom_side == "Left" else right_elbow_angle
            )
        else:
            bottom_side, bottom_arm_angle = None, None

        measurements = [
            ("Head down", head_down_angle, ""),
            ("Torso lean", torso_angle, "forward is +"),
            ("Left elbow", left_elbow_angle, ""),
            ("Right elbow", right_elbow_angle, ""),
            (
                "Bottom arm",
                bottom_arm_angle,
                f"{bottom_side or 'unknown'}",
            ),
            (
                "Hand-line angle",
                hand_line_angle,
                "",
            ),
        ]
        # panel_x = max(20, image_width - 520)
        # panel_y = 28
        # line_height = 26
        # panel_height = 48 + line_height * (len(measurements) + 3)
        # cv2.rectangle(
        #     annotated_image,
        #     (panel_x, panel_y),
        #     (image_width - 16, min(panel_y + panel_height, image_height - 12)),
        #     (255, 255, 255),
        #     -1,
        # )
        # cv2.putText(
        #     annotated_image,
        #     "Form measurements (2D)",
        #     (panel_x + 12, panel_y + 28),
        #     cv2.FONT_HERSHEY_SIMPLEX,
        #     0.68,
        #     (25, 25, 25),
        #     2,
        #     cv2.LINE_AA,
        # )
        # y = panel_y + 58
        # for label, value, detail in measurements:
        #     rendered_value = "not visible" if value is None else f"{value:+.1f} deg"
        #     cv2.putText(
        #         annotated_image,
        #         f"{label}: {rendered_value}",
        #         (panel_x + 12, y),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.49,
        #         (30, 30, 30),
        #         1,
        #         cv2.LINE_AA,
        #     )
        #     cv2.putText(
        #         annotated_image,
        #         detail,
        #         (panel_x + 250, y),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.41,
        #         (90, 90, 90),
        #         1,
        #         cv2.LINE_AA,
        #     )
        #     y += line_height

        torso_length = (
            float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
            if shoulder_midpoint is not None and hip_midpoint is not None
            else None
        )
        hip_offset = None
        if right_wrist is not None and hip_midpoint is not None:
            hip_offset = FORWARD_IMAGE_DIRECTION * (
                right_wrist[0] - hip_midpoint[0]
            )
        if hand_midpoint is not None and hip_midpoint is not None and torso_length:
            hand_hip_ratio = math.hypot(
                hand_midpoint[0] - hip_midpoint[0],
                hand_midpoint[1] - hip_midpoint[1],
            ) / torso_length
        else:
            hand_hip_ratio = None
        if hand_midpoint is not None and eye_midpoint is not None and torso_length:
            top_hand_eye_ratio = abs(
                get_top_hand_y((None, None, None, None, left_wrist, None, None, right_wrist))
                - eye_midpoint[1]
            ) / torso_length
        else:
            top_hand_eye_ratio = None

        extra_rows = [
            (
                "Right wrist - hip",
                "not visible" if hip_offset is None else f"{hip_offset:+.0f} px",
            ),
            (
                "Hands - hip distance",
                "not visible" if hand_hip_ratio is None else f"{hand_hip_ratio:.2f} torso",
            ),
            (
                "Top hand - eye",
                "not visible" if top_hand_eye_ratio is None else f"{top_hand_eye_ratio:.2f} torso",
            ),
        ]
        # for label, value in extra_rows:
        #     cv2.putText(
        #         annotated_image,
        #         f"{label}: {value}",
        #         (panel_x + 12, y),
        #         cv2.FONT_HERSHEY_SIMPLEX,
        #         0.49,
        #         (30, 30, 30),
        #         1,
        #         cv2.LINE_AA,
        #     )
        #     y += line_height

    return annotated_image


def main():
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(f"Input video not found: {VIDEO_PATH}")
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Pose model not found: {MODEL_PATH}")

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=VisionRunningMode.VIDEO,
        output_segmentation_masks=False,
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open input video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or frame_width <= 0 or frame_height <= 0:
        cap.release()
        raise RuntimeError(f"Input video has invalid metadata: {VIDEO_PATH}")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH), fourcc, fps, (frame_width, frame_height)
    )
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Could not create output video: {OUTPUT_VIDEO_PATH}")

    angle_samples = []
    frame_index = 0
    print("Processing video and tracking elbow angles...")

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break

                    time_seconds = frame_index / fps
                    frame_timestamp_ms = int(time_seconds * 1000)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)

                    left_angle = None
                    right_angle = None
                    torso_lean_angle = None
                    if result.pose_landmarks:
                        landmarks = result.pose_landmarks[0]
                        left_angle = calculate_elbow_angle(
                            landmarks[11], landmarks[13], landmarks[15],
                            frame_width, frame_height,
                        )
                        right_angle = calculate_elbow_angle(
                            landmarks[12], landmarks[14], landmarks[16],
                            frame_width, frame_height,
                        )
                        torso_lean_angle, shoulder_midpoint, hip_midpoint = calculate_torso_lean_angle(
                            landmarks, frame_width, frame_height
                        )
                        head_down_angle = calculate_head_down_angle(
                            landmarks, frame_width, frame_height
                        )
                        eye_midpoint = visible_midpoint(
                            landmarks, (2, 5), frame_width, frame_height
                        )
                        torso_length = (
                            float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
                            if shoulder_midpoint is not None and hip_midpoint is not None
                            else None
                        )
                        left_wrist_point = landmark_pixel_point(
                            landmarks[15], frame_width, frame_height
                        )
                        right_wrist_point = landmark_pixel_point(
                            landmarks[16], frame_width, frame_height
                        )
                        visible_wrist_points = [
                            point for point in (left_wrist_point, right_wrist_point)
                            if point is not None
                        ]
                        hand_midpoint = (
                            tuple(np.mean(visible_wrist_points, axis=0))
                            if visible_wrist_points else None
                        )
                        hand_line_angle = calculate_hand_line_angle(
                            left_wrist_point, right_wrist_point
                        )
                        hip_midpoint = visible_midpoint(
                            landmarks, HIP_LANDMARKS, frame_width, frame_height
                        )
                        annotated_frame = draw_landmarks_on_image(rgb_frame, result)
                        output_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_RGB2BGR)
                    else:
                        head_down_angle = None
                        eye_midpoint = None
                        torso_length = None
                        left_wrist_point = None
                        right_wrist_point = None
                        hand_midpoint = None
                        hand_line_angle = None
                        hip_midpoint = None
                        output_frame = frame

                    angle_samples.append((
                        time_seconds,
                        left_angle,
                        right_angle,
                        torso_lean_angle,
                        left_wrist_point,
                        hand_midpoint,
                        hip_midpoint,
                        right_wrist_point,
                        head_down_angle,
                        eye_midpoint,
                        torso_length,
                        hand_line_angle,
                    ))
                    out.write(output_frame)
                    frame_index += 1
    finally:
        out.release()

    if not angle_samples:
        raise RuntimeError(f"No frames could be read from input video: {VIDEO_PATH}")

    print(f"Annotated video saved to {OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
