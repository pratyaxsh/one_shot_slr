"""Datasets for training and evaluation.

Expected folder layout (class ids must be integers):
    <data_loc>/<class_id>/<sample>.npy      each file has shape (60, 258)
"""
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def generate_file_dic_for_data(data_loc):
    """Return {class_id: [path, ...]} with paths sorted, so runs are repeatable."""
    file_dic = {}

    for root, dirs, files in os.walk(data_loc):
        for file_name in files:
            source_path = Path(os.path.join(root, file_name))
            file_dic.setdefault(int(source_path.parent.stem), [])
            file_dic[int(source_path.parent.stem)].append(source_path)

    return {label: sorted(paths) for label, paths in sorted(file_dic.items())}


def get_relative_to_nose(arr):
    """Move the origin to the nose of the first frame.

    arr: (frames, 258). The nose (pose point 0) of frame 0 is subtracted from the
    x, y, z of every pose and hand point in every frame. Visibility is not changed.
    """
    num_frames = arr.shape[0]
    pose = arr[:, : 33 * 4].reshape(num_frames, 33, 4)  # (frames, 33, 4)
    hands = arr[:, 33 * 4 :].reshape(num_frames, -1, 3)  # (frames, 42, 3)
    nose = pose[0, 0].copy().reshape(1, -1)  # (1, 4)
    nose[0, -1] = 0  # do not shift the visibility value
    transformed_pose = pose - nose
    transformed_hands = hands - nose[:, :-1]
    return np.hstack(
        [
            transformed_pose.reshape(num_frames, -1),
            transformed_hands.reshape(num_frames, -1),
        ]
    )


def load_keypoint(keypoint_path):
    """Load one sample as a float tensor of shape (frames, 258)."""
    data = get_relative_to_nose(np.load(keypoint_path))
    return torch.tensor(data, dtype=torch.float32)


class SiameseValidationDataset(Dataset):
    """Every sample in `data_loc`, as (keypoints (60, 258), class_id)."""

    def __init__(self, data_loc) -> None:
        file_dic = generate_file_dic_for_data(data_loc)
        file_with_label = {v: k for k, lst in file_dic.items() for v in lst}
        self.file_loc = list(file_with_label.keys())
        self.labels = list(file_with_label.values())

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = load_keypoint(self.file_loc[idx])
        y = self.labels[idx]
        return x, y


class SiameseFeatureExtractorDataset(SiameseValidationDataset):
    """One reference sample per class (the first file in sorted order).

    These are the "one shot" examples: their embeddings form the gallery that
    every other sample is matched against.
    """

    def __init__(self, data_loc) -> None:
        file_dic = generate_file_dic_for_data(data_loc)
        one_sample_file_dic = {k: v[0] for k, v in file_dic.items()}
        self.file_loc = list(one_sample_file_dic.values())
        self.labels = list(one_sample_file_dic.keys())


class SiameseLandmarkDataloader:
    """Yields training batches of matching pairs.

    One step per file: that file is the anchor. A batch is two tensors, each of
    shape (batch_size, 60, 258):
        row 0      : (anchor, another sample of the same class)
        rows 1..B-1: (sample, another sample of the same class), each row from a
                     different class, and never the anchor's class
    So row i of set1 and row i of set2 always match, and rows i != j never match.
    Needs: batch_size - 1 <= number_of_classes - 1, and >= 2 samples per class.
    """

    def __init__(self, data_loc, batch_size, shuffle=True):
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.current_idx = -1

        self.file_dic = generate_file_dic_for_data(data_loc)
        self.files = [
            file_name
            for file_in_dic in self.file_dic.values()
            for file_name in file_in_dic
        ]
        if self.shuffle:
            random.shuffle(self.files)

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        return self

    def __next__(self):
        self.current_idx += 1

        if self.current_idx == len(self.files):
            self.current_idx = -1
            if self.shuffle:
                random.shuffle(self.files)
            raise StopIteration

        return self.get_batch_for_anchor(self.files[self.current_idx], self.batch_size)

    def get_batch_for_anchor(self, anchor_path, batch_size):
        landmark_paths1, landmark_paths2 = self.get_batch_paths_for_anchor(
            anchor_path, batch_size
        )
        batch_set1 = torch.stack([load_keypoint(path) for path in landmark_paths1])
        batch_set2 = torch.stack([load_keypoint(path) for path in landmark_paths2])
        return batch_set1, batch_set2

    def get_positive_example(self, anchor_path):
        class_label = int(anchor_path.parent.stem)
        possible_positive_example = random.choice(self.file_dic[class_label])
        while anchor_path == possible_positive_example:
            possible_positive_example = random.choice(self.file_dic[class_label])
        return possible_positive_example

    def get_random_negative_example(self, anchor_path, required_examples):
        class_label = int(anchor_path.parent.stem)
        possible_classes = set(self.file_dic.keys()) - set([class_label])

        assert required_examples <= len(
            possible_classes
        ), "Batch size can't be more then number of available classes"

        landmark_set1 = []
        landmark_set2 = []

        for classes in random.sample(list(possible_classes), required_examples):
            example1, example2 = random.sample(self.file_dic[classes], 2)
            landmark_set1.append(example1)
            landmark_set2.append(example2)

        return landmark_set1, landmark_set2

    def get_batch_paths_for_anchor(self, anchor_path, batch_size):
        (
            negative_landmark_set1,
            negative_landmark_set2,
        ) = self.get_random_negative_example(anchor_path, batch_size - 1)
        positive_example = self.get_positive_example(anchor_path)
        return [anchor_path] + negative_landmark_set1, [
            positive_example
        ] + negative_landmark_set2
