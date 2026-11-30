import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import draw_joints as dj
import detect_stroke as ds

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"

VIDEO_PATH = BASE_DIR / "training_videos/paddler_life_insta_426.mp4"
PADDLER_ID = "paddler_06"
SESSION_ID = "session_01"
VIDEO_ID = VIDEO_PATH.stem

OUTPUT_FRAME_CSV_PATH = BASE_DIR / "frame_measurements.csv"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def save_frame_measurements(angle_samples, annotations):
    """Export all tracked measurements, with one row per video frame."""

    fieldnames = [
        # Video and paddler identification
        "time_seconds",
        "frame_index",
        "paddler_id",
        "session_id",
        "video_id",
        "is_catch",
        "stroke_number",
        "stroke_progress_percent",
        "stroke_phase",
        "stroke_moment",

        # Joint angles
        "left_elbow_degrees",
        "right_elbow_degrees",
        "head_down_angle_degrees",
        "head_relative_to_torso_degrees",

        # Body and arm orientation
        "torso_lean_degrees_forward_positive",
        "left_upper_arm_angle_degrees",
        "left_forearm_angle_degrees",
        "right_upper_arm_angle_degrees",
        "right_forearm_angle_degrees",

        # Hand position and orientation
        "hand_line_angle_degrees_down_to_image_right",
        "right_wrist_hip_offset_torso_ratio",
        "hands_to_hip_distance_torso_ratio",
        "left_wrist_head_distance_torso_ratio",

        # Landmark tracking quality
        "left_shoulder_visibility",
        "right_shoulder_visibility",
        "left_elbow_visibility",
        "right_elbow_visibility",
        "left_wrist_visibility",
        "right_wrist_visibility",
        "left_hip_visibility",
        "right_hip_visibility",
        "right_ear_visibility",
    ]
    write_header = (
        not OUTPUT_FRAME_CSV_PATH.exists()
        or OUTPUT_FRAME_CSV_PATH.stat().st_size == 0
    )
    with OUTPUT_FRAME_CSV_PATH.open(
        "a", newline="", encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()

        for frame_index, sample in enumerate(angle_samples):
            torso_length = sample[10]
            wrist_offset = dj.right_wrist_hip_offset(sample)

            # Normalize wrist position by torso length so measurements
            # are less dependent on the paddler's size and camera distance.
            wrist_offset_ratio = (
                wrist_offset / torso_length
                if wrist_offset is not None
                and torso_length is not None
                and torso_length > 0
                else None
            )

            annotation = annotations[frame_index]

            writer.writerow({
                "time_seconds": sample[0],
                "frame_index": frame_index,
                "paddler_id": PADDLER_ID,
                "session_id": SESSION_ID,
                "video_id": VIDEO_ID,
                "is_catch": annotation["is_catch"],
                "stroke_number": annotation["stroke_number"],
                "stroke_progress_percent": annotation["stroke_progress_percent"],
                "stroke_phase": annotation["stroke_phase"],
                "stroke_moment": annotation["stroke_moment"],

                "left_elbow_degrees": sample[1],
                "right_elbow_degrees": sample[2],
                "torso_lean_degrees_forward_positive": sample[3],
                "head_down_angle_degrees": sample[8],
                "head_relative_to_torso_degrees": sample[12],

                "left_upper_arm_angle_degrees": sample[13],
                "left_forearm_angle_degrees": sample[14],
                "right_upper_arm_angle_degrees": sample[15],
                "right_forearm_angle_degrees": sample[16],

                "hand_line_angle_degrees_down_to_image_right": sample[11],
                "right_wrist_hip_offset_torso_ratio": wrist_offset_ratio,
                "hands_to_hip_distance_torso_ratio": dj.hands_hip_distance_ratio(sample),
            })

    print(f"Frame measurements saved to {OUTPUT_FRAME_CSV_PATH}")


def annotate_strokes(angle_samples, intervals):
    """Assign phase labels and event labels to every frame."""

    annotations = [
        {
            "is_catch": False,
            "stroke_number": None,
            "stroke_progress_percent": None,
            "stroke_phase": None,
            "stroke_moment": None,
        }
        for _ in angle_samples
    ]

    # Mark every detected catch.
    for interval in intervals:
        catch_index = interval["catch"]

        annotations[catch_index]["is_catch"] = True
        annotations[catch_index]["stroke_moment"] = "Catch"

    # Also mark the final catch, which starts the next cycle.
    final_catch = intervals[-1]["next_catch"]
    annotations[final_catch]["is_catch"] = True
    annotations[final_catch]["stroke_moment"] = "Catch"

    for stroke_number, interval in enumerate(intervals, start=1):

        catch = interval["catch"]
        exit_index = interval["exit"]
        setup = interval["setup"]
        next_catch = interval["next_catch"]

        # Mark the detected transition moments.
        annotations[exit_index]["stroke_moment"] = "Exit"
        annotations[setup]["stroke_moment"] = "Setup"

        start_time = angle_samples[catch][0]
        end_time = angle_samples[next_catch][0]
        duration = end_time - start_time

        if duration <= 0:
            continue

        for index in range(catch, next_catch):

            current_time = angle_samples[index][0]

            progress = (
                (current_time - start_time) / duration
            ) * 100

            # Determine the phase using the boundary indices.
            if index < exit_index:
                phase = "Pull"
            elif index < setup:
                phase = "Recovery"
            else:
                phase = "Catch"

            annotations[index].update({
                "stroke_number": stroke_number,
                "stroke_progress_percent": progress,
                "stroke_phase": phase,
            })

    return annotations

def export_stroke_phase_images(video_path, intervals, annotations):
    """
    Export representative images from each stroke phase.

    Creates:
        stroke_images/
            stroke_01/
                catch.jpg
                pull.jpg
                exit.jpg
                recovery.jpg
                setup.jpg
            stroke_02/
                ...
    """

    output_dir = BASE_DIR / "stroke_images"
    output_dir.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    try:
        for stroke_number, interval in enumerate(intervals, start=1):

            stroke_dir = output_dir / f"stroke_{stroke_number:02d}"
            stroke_dir.mkdir(exist_ok=True)

            catch = interval["catch"]
            exit_index = interval["exit"]
            setup = interval["setup"]
            next_catch = interval["next_catch"]

            # Select representative frames from each phase.
            phase_frames = {
                "catch": catch,
                "pull": (catch + exit_index) // 2,
                "exit": exit_index,
                "recovery": (exit_index + setup) // 2,
                "setup": setup,
            }

            for phase_name, frame_index in phase_frames.items():

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ret, frame = cap.read()

                if not ret:
                    print(
                        f"Could not read frame {frame_index}"
                    )
                    continue

                # Add phase information to the image.
                cv2.putText(
                    frame,
                    f"Stroke {stroke_number} - {phase_name.upper()}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                image_path = (
                    stroke_dir / f"{phase_name}.jpg"
                )

                cv2.imwrite(str(image_path), frame)

    finally:
        cap.release()

    print(f"Stroke images exported to {output_dir}")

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
                    left_angle = dj.calculate_elbow_angle(
                        landmarks[11], landmarks[13], landmarks[15],
                        frame_width, frame_height,
                    )
                    right_angle = dj.calculate_elbow_angle(
                        landmarks[12], landmarks[14], landmarks[16],
                        frame_width, frame_height,
                    )
                    torso_lean_angle, shoulder_midpoint, hip_midpoint = dj.calculate_torso_lean_angle(
                        landmarks, frame_width, frame_height
                    )
                    head_down_angle = dj.calculate_head_down_angle(
                        landmarks, frame_width, frame_height
                    )
                    head_relative_angle = dj.calculate_head_relative_to_torso(
                        landmarks, frame_width, frame_height
                    )
                    left_upper_arm_angle, left_forearm_angle = (
                        dj.calculate_arm_segment_angles(
                            landmarks[11], landmarks[13], landmarks[15],
                            frame_width, frame_height
                        )
                    )
                    right_upper_arm_angle, right_forearm_angle = (
                        dj.calculate_arm_segment_angles(
                            landmarks[12], landmarks[14], landmarks[16],
                            frame_width, frame_height
                        )
                    )
                    eye_midpoint = dj.visible_midpoint(
                        landmarks, (2, 5), frame_width, frame_height
                    )
                    torso_length = (
                        float(np.linalg.norm(shoulder_midpoint - hip_midpoint))
                        if shoulder_midpoint is not None and hip_midpoint is not None
                        else None
                    )
                    left_wrist_point = dj.landmark_pixel_point(
                        landmarks[15], frame_width, frame_height
                    )
                    right_wrist_point = dj.landmark_pixel_point(
                        landmarks[16], frame_width, frame_height
                    )
                    if left_wrist_point is not None and right_wrist_point is not None:
                        hand_midpoint = tuple(
                            np.mean([left_wrist_point, right_wrist_point], axis=0)
                        )
                    else:
                        hand_midpoint = None
                    hand_line_angle = dj.calculate_hand_line_angle(
                        left_wrist_point, right_wrist_point
                    )
                else:
                    head_down_angle = None
                    head_relative_angle = None
                    left_upper_arm_angle = None
                    left_forearm_angle = None
                    right_upper_arm_angle = None
                    right_forearm_angle = None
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
                    head_relative_angle,
                    left_upper_arm_angle,
                    left_forearm_angle,
                    right_upper_arm_angle,
                    right_forearm_angle,
                ))
                frame_index += 1
    finally:
        cap.release()

    if not angle_samples:
        raise RuntimeError(f"No frames could be read from input video: {VIDEO_PATH}")

    intervals = ds.select_stroke_moments(angle_samples, fps)

    annotations = annotate_strokes(angle_samples, intervals)

    # Uncomment this to double check phases
    # export_stroke_phase_images(
    #     VIDEO_PATH,
    #     intervals,
    #     annotations,
    # )

    print(f"Detected catches: {len(intervals) + 1}")
    print(f"Complete strokes: {len(intervals)}")

    for i, interval in enumerate(intervals, start=1):
        print(
            f"Stroke {i}: "
            f"Catch={interval['catch']}, "
            f"Exit={interval['exit']}, "
            f"Setup={interval['setup']}, "
            f"Next Catch={interval['next_catch']}"
        )

    # Export frame measurements and stroke annotations together
    save_frame_measurements(angle_samples, annotations)

if __name__ == "__main__":
    main()
