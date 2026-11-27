"""Step 1: turn every video into a keypoint array of shape (num_frames, 258).

Per frame (MediaPipe Holistic):
    pose        33 points x (x, y, z, visibility) = 132 values
    left hand   21 points x (x, y, z)             =  63 values
    right hand  21 points x (x, y, z)             =  63 values
    total                                         = 258 values
A part that is not detected in a frame is filled with zeros.
"""
import argparse

import cv2
import mediapipe as mp
import numpy as np

from fileutils import map_dir

mp_holistic = mp.solutions.holistic


def mediapipe_detection(image, model):
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # COLOR CONVERSION BGR 2 RGB
    image.flags.writeable = False  # Image is no longer writeable
    results = model.process(image)  # Make prediction
    image.flags.writeable = True  # Image is now writeable
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)  # COLOR COVERSION RGB 2 BGR
    return image, results


def extract_keypoints(results):
    pose = (
        np.array(
            [
                [res.x, res.y, res.z, res.visibility]
                for res in results.pose_landmarks.landmark
            ]
        ).flatten()
        if results.pose_landmarks
        else np.zeros(33 * 4)
    )
    lh = (
        np.array(
            [[res.x, res.y, res.z] for res in results.left_hand_landmarks.landmark]
        ).flatten()
        if results.left_hand_landmarks
        else np.zeros(21 * 3)
    )
    rh = (
        np.array(
            [[res.x, res.y, res.z] for res in results.right_hand_landmarks.landmark]
        ).flatten()
        if results.right_hand_landmarks
        else np.zeros(21 * 3)
    )
    return np.concatenate([pose, lh, rh])


def extract_keypoint_from_mov(video_path):
    """Return an array of shape (num_frames, 258) for one video."""
    cap = cv2.VideoCapture(video_path)
    vid_landmarks = []
    # Set mediapipe model
    with mp_holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while True:
            # Read feed
            ret, frame = cap.read()

            # Check if the frame was read successfully
            if not ret:
                break

            # Make detections
            image, results = mediapipe_detection(frame, holistic)
            keypoint = extract_keypoints(results)
            vid_landmarks.append(keypoint)
    cap.release()
    return np.array(vid_landmarks)


def extract_keypoint_for_dir(source_dir, destination_dir):
    def process(source_path, destination_path):
        np.save(destination_path, extract_keypoint_from_mov(source_path))

    map_dir(source_dir, destination_dir, process)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, help="folder of videos: <src>/<class_id>/<video>")
    parser.add_argument("--dst", required=True, help="output folder for .npy keypoint files")
    args = parser.parse_args()
    extract_keypoint_for_dir(source_dir=args.src, destination_dir=args.dst)
