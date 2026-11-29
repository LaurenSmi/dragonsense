from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

import draw_joints as dj
import detect_stroke as ds

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"
VIDEO_PATH = BASE_DIR / "training_videos/paddler_life_insta_426.mp4"

OUTPUT_VIDEO_PATH = BASE_DIR / "annotated_video.mp4"
OUTPUT_CSV_PATH = BASE_DIR / "analysis_frame_measurements.csv"
REVIEW_CSV_PATH = BASE_DIR / "form_review.csv"

REFERENCE_PATH = BASE_DIR / "learning_outputs" / "reference_ranges.csv"

FPS_CATCH_MIN_DISTANCE = 0.6
CATCH_PROMINENCE = 6.0

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def measure_frame(landmarks, width, height):
    """Use draw_joints.py for all pose calculations."""

    left_elbow = dj.calculate_elbow_angle(
        landmarks[11], landmarks[13], landmarks[15],
        width, height,
    )

    right_elbow = dj.calculate_elbow_angle(
        landmarks[12], landmarks[14], landmarks[16],
        width, height,
    )

    torso_lean, shoulder_midpoint, hip_midpoint = (
        dj.calculate_torso_lean_angle(
            landmarks, width, height
        )
    )

    head_down = dj.calculate_head_down_angle(
        landmarks, width, height
    )

    head_relative = dj.calculate_head_relative_to_torso(
        landmarks, width, height
    )

    left_upper, left_forearm = dj.calculate_arm_segment_angles(
        landmarks[11],
        landmarks[13],
        landmarks[15],
        width,
        height,
    )

    right_upper, right_forearm = dj.calculate_arm_segment_angles(
        landmarks[12],
        landmarks[14],
        landmarks[16],
        width,
        height,
    )

    left_wrist = dj.landmark_pixel_point(
        landmarks[15], width, height
    )

    right_wrist = dj.landmark_pixel_point(
        landmarks[16], width, height
    )

    visible_wrists = [
        point for point in (left_wrist, right_wrist)
        if point is not None
    ]

    hand_midpoint = (
        np.mean(visible_wrists, axis=0)
        if visible_wrists else None
    )

    hand_line_angle = dj.calculate_hand_line_angle(
        left_wrist, right_wrist
    )

    # Use the same hip midpoint definition as torso measurement.
    hip_midpoint = dj.visible_midpoint(
        landmarks,
        dj.HIP_LANDMARKS,
        width,
        height,
    )

    torso_length = (
        float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
        if shoulder_midpoint is not None and hip_midpoint is not None
        else None
    )

    # Signed horizontal wrist-to-hip offset.
    wrist_offset = None

    if right_wrist is not None and hip_midpoint is not None:
        wrist_offset = (
            dj.FORWARD_IMAGE_DIRECTION
            * (right_wrist[0] - hip_midpoint[0])
        )

    wrist_offset_ratio = (
        wrist_offset / torso_length
        if wrist_offset is not None and torso_length is not None
        and torso_length > 1e-8
        else None
    )

    hands_hip_ratio = None

    if (
        hand_midpoint is not None
        and hip_midpoint is not None
        and torso_length is not None
        and torso_length > 1e-8
    ):
        hands_hip_ratio = (
            np.linalg.norm(hand_midpoint - hip_midpoint)
            / torso_length
        )

    return {
        "left_elbow_degrees": left_elbow,
        "right_elbow_degrees": right_elbow,
        "head_down_angle_degrees": head_down,
        "head_relative_to_torso_degrees": head_relative,
        "torso_lean_degrees_forward_positive": torso_lean,
        "left_upper_arm_angle_degrees": left_upper,
        "left_forearm_angle_degrees": left_forearm,
        "right_upper_arm_angle_degrees": right_upper,
        "right_forearm_angle_degrees": right_forearm,
        "hand_line_angle_degrees_down_to_image_right": hand_line_angle,
        "right_wrist_hip_offset_torso_ratio": wrist_offset_ratio,
        "hands_to_hip_distance_torso_ratio": hands_hip_ratio,
    }


def load_reference_ranges():
    if not REFERENCE_PATH.is_file():
        print("No reference file found. Skipping reference comparison.")
        return None

    reference = pd.read_csv(REFERENCE_PATH)

    required = {
        "measurement",
        "progress_percent",
        "percentile_10",
        "percentile_90",
        "mean",
    }

    missing = required - set(reference.columns)

    if missing:
        raise ValueError(
            f"Reference file is missing: {sorted(missing)}"
        )

    return reference


def evaluate_measurement(reference, measurement, progress, observed):
    if reference is None or observed is None:
        return "REVIEW", None

    feature = reference[
        reference["measurement"] == measurement
    ]

    if feature.empty or not np.isfinite(observed):
        return "REVIEW", None

    nearest = feature.iloc[
        (feature["progress_percent"] - progress)
        .abs()
        .argmin()
    ]

    lower = nearest["percentile_10"]
    upper = nearest["percentile_90"]
    mean = nearest["mean"]

    if pd.isna(lower) or pd.isna(upper) or pd.isna(mean):
        return "REVIEW", None

    if observed < lower:
        status = "OUTSIDE_LOW"
    elif observed > upper:
        status = "OUTSIDE_HIGH"
    else:
        status = "WITHIN_RANGE"

    return status, float(observed - mean)


def create_reference_review(records, catches, reference):
    if reference is None or len(catches) < 2:
        return pd.DataFrame()

    rows = []

    for start, end in zip(catches[:-1], catches[1:]):
        if end <= start:
            continue

        for index in range(start, end):
            progress = (
                (index - start) / (end - start)
            ) * 100

            record = records[index]

            for feature in ds.FEATURE_COLUMNS:
                status, deviation = evaluate_measurement(
                    reference,
                    feature,
                    progress,
                    record[feature],
                )

                rows.append({
                    "frame_index": index,
                    "stroke_progress_percent": progress,
                    "measurement": feature,
                    "observed_value": record[feature],
                    "status": status,
                    "deviation_from_reference_mean": deviation,
                })

    return pd.DataFrame(rows)

def main():
    if not VIDEO_PATH.is_file():
        raise FileNotFoundError(VIDEO_PATH)

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(MODEL_PATH)

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH)
        ),
        running_mode=VisionRunningMode.VIDEO,
        output_segmentation_masks=False,
    )

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata.")

    out = cv2.VideoWriter(
        str(OUTPUT_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not out.isOpened():
        cap.release()
        raise RuntimeError("Could not create annotated video.")

    records = []
    frame_index = 0

    try:
        with PoseLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()

                if not success:
                    break

                time_seconds = frame_index / fps
                timestamp_ms = int(round(time_seconds * 1000))

                rgb_frame = cv2.cvtColor(
                    frame, cv2.COLOR_BGR2RGB
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = landmarker.detect_for_video(
                    mp_image, timestamp_ms
                )

                measurements = {
                    feature: None for feature in ds.FEATURE_COLUMNS
                }

                annotated_frame = frame

                if result.pose_landmarks:
                    landmarks = result.pose_landmarks[0]

                    measurements = measure_frame(
                        landmarks, width, height
                    )

                    # Drawing is handled by draw_joints.py.
                    annotated_rgb = dj.draw_landmarks_on_image(
                        rgb_frame, result
                    )

                    annotated_frame = cv2.cvtColor(
                        annotated_rgb, cv2.COLOR_RGB2BGR
                    )

                records.append({
                    "frame_index": frame_index,
                    "time_seconds": time_seconds,
                    "is_catch": False,
                    **measurements,
                })

                out.write(annotated_frame)
                frame_index += 1

    finally:
        cap.release()
        out.release()

    if not records:
        raise RuntimeError("No frames were processed.")

    # Detect and label catches.
    catches = ds.detect_catches(records, fps)

    for index in catches:
        records[index]["is_catch"] = True

    print(f"Processed {len(records)} frames.")
    print(f"Detected {len(catches)} possible catches.")

    # Save the complete frame-level dataset.
    dataframe = pd.DataFrame(records)

    columns = [
        "frame_index",
        "time_seconds",
        "is_catch",
        *ds.FEATURE_COLUMNS,
    ]

    dataframe = dataframe[columns]
    dataframe.to_csv(OUTPUT_CSV_PATH, index=False)

    print(f"Frame data saved to: {OUTPUT_CSV_PATH}")

    # Compare with learned reference ranges.
    reference = load_reference_ranges()

    review = create_reference_review(
        records, catches, reference
    )

    if not review.empty:
        review.to_csv(REVIEW_CSV_PATH, index=False)
        print(f"Reference review saved to: {REVIEW_CSV_PATH}")

    print(f"Annotated video saved to: {OUTPUT_VIDEO_PATH}")


if __name__ == "__main__":
    main()
