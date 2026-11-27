"""Step 2: resample every keypoint array to the same number of frames.

(num_frames, 258) -> (frame_length, 258), default frame_length = 60.
- Longer videos: keep the first frame plus the frames with the most movement.
- Shorter videos: insert new frames at random places. A new frame is the
  average of the frame before it and the next original frame.
"""
import argparse
import random

import numpy as np

from fileutils import map_dir


def interpolate_frames(video_embedding, required_frame_length):
    fin_array = np.empty(
        (required_frame_length, video_embedding.shape[1]), dtype="float"
    )
    additional_required_rows = required_frame_length - video_embedding.shape[0]
    idx_to_interpolate = set(
        random.sample(range(1, required_frame_length - 1), additional_required_rows)
    )

    assert (
        len(idx_to_interpolate) == additional_required_rows
    ), "Generated duplicate indexes"

    curr_original_frame = 0
    for i in range(required_frame_length):
        if i in idx_to_interpolate:
            fin_array[i] = (fin_array[i - 1] + video_embedding[curr_original_frame]) / 2
        else:
            fin_array[i] = video_embedding[curr_original_frame]
            curr_original_frame += 1
    assert (
        curr_original_frame == video_embedding.shape[0]
    ), "Didn't iterate through all original frames"

    return fin_array


def reduce_frames(video_embedding, required_frame_length):
    # "Movement" of frame t = largest (signed) change of any value from frame t-1 to t.
    if required_frame_length == 1:
        return np.vstack([video_embedding[0]])

    diff_between_frames = video_embedding[1:] - video_embedding[:-1]
    max_movement = np.max(diff_between_frames, axis=1)
    max_movement_indexes = np.argsort(max_movement)[::-1] + 1

    required_max_movement_frames = video_embedding[
        sorted(max_movement_indexes[: required_frame_length - 1])
    ]

    return np.vstack([video_embedding[0], required_max_movement_frames])


def convert_to_required_number_of_frames(video_embedding, required_frame_length):
    num_frames = video_embedding.shape[0]
    if num_frames == required_frame_length:
        return video_embedding
    elif num_frames > required_frame_length:
        return reduce_frames(video_embedding, required_frame_length)
    else:
        return interpolate_frames(video_embedding, required_frame_length)


def operate_on_file(source_file, frame_length):
    data = np.load(source_file)
    return convert_to_required_number_of_frames(data, frame_length)


def preprocess_dir(source_dir, destination_dir, frame_length):
    def process(source_path, destination_path):
        np.save(destination_path, operate_on_file(source_path, frame_length))

    map_dir(source_dir, destination_dir, process)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", required=True, help="folder of raw keypoint .npy files")
    parser.add_argument("--dst", required=True, help="output folder for fixed-length .npy files")
    parser.add_argument("--num-frames", type=int, default=60)
    args = parser.parse_args()
    preprocess_dir(source_dir=args.src, destination_dir=args.dst, frame_length=args.num_frames)
