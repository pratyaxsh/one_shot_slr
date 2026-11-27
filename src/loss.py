import einops
import torch


def TripletLossFn(v1, v2, device, margin=0.25):
    """Batch triplet loss with a hard negative and a mean negative.

    Same formulation as the triplet loss in the Siamese-network lab of the
    deeplearning.ai NLP Specialization (Course 3), written in PyTorch.

    Args:
        v1: (B, D) unit-length embeddings. Row i is an anchor.
        v2: (B, D) unit-length embeddings. Row i matches row i of v1; every other
            row is from a different class (see SiameseLandmarkDataloader).
        device: device of v1 and v2.
        margin: wanted gap between the positive and the negative similarity.

    Returns:
        A scalar tensor: mean over the B anchors of
        max(0, margin - pos + hardest_neg) + max(0, margin - pos + mean_neg).
    """
    # Cosine similarity of every pair, because rows have length 1: (B, B)
    scores = einops.einsum(v1, v2, "b_v1 num_dim, b_v2 num_dim -> b_v1 b_v2")
    batch_size = len(scores)
    eye = torch.eye(batch_size, device=device)

    # Similarity of each anchor to its own match: (B,)
    positive = torch.diag(scores)

    # Hardest negative: the most similar wrong match. Subtract 2 on the diagonal
    # (cosine is >= -1) so the positive is never picked: (B,)
    closest_negative = einops.reduce(scores - 2.0 * eye, "i j -> i", "max")

    # Mean negative: average similarity to all wrong matches: (B,)
    mean_negative = einops.reduce(scores * (1.0 - eye), "i j -> i", "sum") / (
        batch_size - 1
    )

    triplet_loss1 = torch.clamp(margin - positive + closest_negative, min=0.0)
    triplet_loss2 = torch.clamp(margin - positive + mean_negative, min=0.0)

    return torch.mean(triplet_loss1 + triplet_loss2)
