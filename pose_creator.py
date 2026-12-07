import json
from pathlib import Path

import cv2
import mediapipe as mp

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "pose_landmarker_full.task"

VIDEO_PATH = BASE_DIR / "anna-perg.mp4"

OUTPUT_POSE_NDJSON_PATH = BASE_DIR / "pose.ndjson"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

def save_pose_landmarks(pose_frames):
    """Write one raw pose-landmark record per video frame."""

    with OUTPUT_POSE_NDJSON_PATH.open("w", encoding="utf-8") as ndjson_file:
        for record in pose_frames:
            ndjson_file.write(json.dumps(record, allow_nan=False) + "\n")

    print(f"Pose landmarks saved to {OUTPUT_POSE_NDJSON_PATH}")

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

    pose_frames = []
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

                landmarks = result.pose_landmarks[0] if result.pose_landmarks else []
                pose_frames.append({
                    "frameIndex": frame_index,
                    "timestampMs": frame_timestamp_ms,
                    "landmarks": [
                        {
                            "x": landmark.x,
                            "y": landmark.y,
                            "z": landmark.z,
                            "visibility": landmark.visibility,
                            "presence": landmark.presence,
                        }
                        for landmark in landmarks
                    ],
                })

                frame_index += 1
    finally:
        cap.release()

    save_pose_landmarks(pose_frames)


if __name__ == "__main__":
    main()
