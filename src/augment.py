"""Step 3 (optional): write 5 augmented copies of every fixed-length keypoint file.

For `x.npy` it writes x.npy (copy) and x_shifted_by_time, x_flipped, x_shifted,
x_scaled, x_rotated. Every file keeps the shape (frames, 258).
Coordinates are MediaPipe image coordinates: x and y are in [0, 1].
"""
import argparse
import random

import numpy as np

from fileutils import map_dir

MIN_SHIFT = 0.1
MAX_SHIFT = 0.4

MIN_SCALE = 0.7
MAX_SCALE = 1.3

MIN_FRAME = 2
MAX_FRAME = 10


def get_pose_and_other_landmark(arr):
    pose = arr[:, : 33 * 4].reshape(-1, 33, 4)
    lh = arr[:, 33 * 4 : 33 * 4 + 21 * 3].reshape(-1, 21, 3)
    rh = arr[:, 33 * 4 + 21 * 3 :].reshape(-1, 21, 3)
    return pose, lh, rh


def shift_along_time(data):
    # Roll whole frames in time (frames that fall off one end come back at the other).
    num_frames_to_move = random.randint(MIN_FRAME, MAX_FRAME)
    return np.roll(data, (num_frames_to_move + 1) * random.choice([1, -1]), axis=0)


def flip(arr):
    # Mirror x. Note: left-hand and right-hand slots are not swapped.
    arr = arr.copy()
    pose, lh, rh = get_pose_and_other_landmark(arr)
    pose[:, :, 0] = 1 - pose[:, :, 0]
    rh[:, :, 0] = 1 - rh[:, :, 0]
    lh[:, :, 0] = 1 - lh[:, :, 0]
    return np.hstack(
        [
            pose.reshape(arr.shape[0], -1),
            lh.reshape(arr.shape[0], -1),
            rh.reshape(arr.shape[0], -1),
        ]
    )


def shift_to_right_left(arr):
    shift = random.uniform(MIN_SHIFT, MAX_SHIFT) * random.choice([1, -1])
    arr = arr.copy()
    pose, lh, rh = get_pose_and_other_landmark(arr)
    pose[:, :, 0] = shift + pose[:, :, 0]
    rh[:, :, 0] = shift + rh[:, :, 0]
    lh[:, :, 0] = shift + lh[:, :, 0]
    return np.hstack(
        [
            pose.reshape(arr.shape[0], -1),
            lh.reshape(arr.shape[0], -1),
            rh.reshape(arr.shape[0], -1),
        ]
    )


def scale_image(arr):
    scale = random.uniform(MIN_SCALE, MAX_SCALE)
    axis = random.choice([0, 1])
    arr = arr.copy()
    pose, lh, rh = get_pose_and_other_landmark(arr)
    pose[:, :, axis] = scale * pose[:, :, axis]
    rh[:, :, axis] = scale * rh[:, :, axis]
    lh[:, :, axis] = scale * lh[:, :, axis]
    return np.hstack(
        [
            pose.reshape(arr.shape[0], -1),
            lh.reshape(arr.shape[0], -1),
            rh.reshape(arr.shape[0], -1),
        ]
    )


def rotate_7_degree(pose, way):
    # Rotate (x, y) by 7 degrees around the image origin (0, 0), not the image centre.
    theta = 7 * way * (np.pi / 180)
    c, s = np.cos(theta), np.sin(theta)
    rotation_matrix = np.array([[c, -s], [s, c]])

    rotated = pose @ rotation_matrix

    return rotated


def rotate_image(arr):
    way = random.choice([1, -1])

    arr = arr.copy()
    pose, lh, rh = get_pose_and_other_landmark(arr)
    pose[:, :, :2] = rotate_7_degree(pose[:, :, :2], way)
    rh[:, :, :2] = rotate_7_degree(rh[:, :, :2], way)
    lh[:, :, :2] = rotate_7_degree(lh[:, :, :2], way)
    return np.hstack(
        [
            pose.reshape(arr.shape[0], -1),
            lh.reshape(arr.shape[0], -1),
            rh.reshape(arr.shape[0], -1),
        ]
    )


AUGMENT_FNS = [shift_along_time, flip, shift_to_right_left, scale_image, rotate_image]
FILE_SUFFIXES = ["shifted_by_time", "flipped", "shifted", "scaled", "rotated"]


def augment(src, dest):
    data = np.load(src)
    np.save(dest, data)
    for fn, suffix in zip(AUGMENT_FNS, FILE_SUFFIXES):
        file_name = f"{dest[:-4]}_{suffix}.npy"
        transformed_data = fn(data)
        np.save(file_name, transformed_data)


def augment_dir(source_dir, destination_dir):
    map_dir(source_dir, destination_dir, augment)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, help="folder of fixed-length .npy files")
    parser.add_argument("--dst", required=True, help="output folder (originals + augmented copies)")
    args = parser.parse_args()
    augment_dir(source_dir=args.src, destination_dir=args.dst)
