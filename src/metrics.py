import numpy as np
import einops
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


def get_prediction(feature_space, current_embed):
    """Nearest-neighbour classification.

    feature_space: {label: embedding (D,)}, one reference embedding per class (the gallery).
    current_embed: (B, D) query embeddings.
    Returns the label of the most similar reference for each query (list of length B).
    """
    labels = list(feature_space.keys())
    feature_encoding = np.vstack(list(feature_space.values()))  # (num_classes, D)
    similarity = cosine_similarity(feature_encoding, current_embed)  # (B, num_classes)
    predictions = np.argmax(similarity, axis=-1)  # (B,)
    return [labels[p] for p in predictions]


def cosine_similarity(feature_encoding: np.ndarray, curr_feature: np.ndarray):
    """Dot product. Equals cosine similarity because the embeddings have length 1."""
    return einops.einsum(
        feature_encoding, curr_feature, "num_possible d, b d -> b num_possible"
    )


class MetricsComputer:
    """Confusion matrix and accuracy for nearest-neighbour predictions over a gallery."""

    def __init__(self, feature_encoding) -> None:
        self.feature_encoding = feature_encoding
        self.labels = list(self.feature_encoding.keys())
        self.confusion_matrix = np.zeros(
            (len(self.labels), len(self.labels)), dtype=int
        )
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}

    def update(self, actual, embedding):
        preds = get_prediction(self.feature_encoding, embedding)
        for l, p in zip(actual, preds):
            self.confusion_matrix[self.label_to_idx[l]][self.label_to_idx[p]] += 1

    def reset(self):
        self.confusion_matrix = np.zeros(
            (len(self.labels), len(self.labels)), dtype=int
        )

    def compute_accuracy(self):
        correct = np.diag(self.confusion_matrix).sum()
        total = self.confusion_matrix.sum()
        return round(correct * 100 / total, 4)

    def plot(self, loc):
        df = pd.DataFrame(
            data=self.confusion_matrix, columns=self.labels, index=self.labels
        )
        fig = plt.figure(figsize=(16,16))
        sns.heatmap(df, annot=True, cmap="viridis")
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Class")
        plt.ylabel("True Class")
        fig.savefig(loc)
        plt.close(fig)
