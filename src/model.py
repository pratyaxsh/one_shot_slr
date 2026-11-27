"""Siamese encoder: one video of keypoints -> one unit-length embedding.

Shapes with the default sizes (B = batch, 60 frames, 258 features,
encoders=[512]*4, fcc=[2048]*2):
    input                     (B, 60, 258)
    LayerNorm + Linear        (B, 60, 512)
    3 transformer blocks      (B, 60, 512)
    max over time             (B, 512)
    MLP head                  (B, 2048)
    divide by L2 norm         (B, 2048), every row has length 1
"""
import math

import einops
import torch
import torch.nn as nn
from torch import Tensor


class KeypointSiameseNetwork(nn.Module):
    """The same encoder (shared weights) is used for both inputs."""

    def __init__(
        self,
        feature_dim: int,
        max_sequence_length: int,
        encoders: list[int],
        fcc: list[int],
        num_heads: int,
        expansion: float,
        dropout_p: float,
        use_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(
            feature_dim=feature_dim,
            max_sequence_length=max_sequence_length,
            encoders=encoders,
            fcc=fcc,
            num_heads=num_heads,
            expansion=expansion,
            dropout_p=dropout_p,
            use_positional_encoding=use_positional_encoding,
        )

    def forward(self, x: Tensor, y: Tensor = None) -> Tensor:
        if y is None:
            return self.encoder(x)
        encoded_x = self.encoder(x)
        encoded_y = self.encoder(y)
        return encoded_x, encoded_y


class FFD(nn.Sequential):
    """One layer of the MLP head: LayerNorm -> Linear -> GELU -> Dropout."""

    def __init__(self, in_dim, out_dim, dropout_p):
        super().__init__(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout_p),
        )


class Encoder(nn.Module):
    """
    encoders: widths of the transformer stack. [512, 512, 512, 512] means a
              258 -> 512 input projection and then 3 blocks (one per pair).
    fcc:      widths of the MLP head after pooling. The output size is fcc[-1].
    """

    def __init__(
        self,
        feature_dim: int,
        max_sequence_length: int,
        encoders: list[int],
        fcc: list[int],
        num_heads: int,
        expansion: float,
        dropout_p: float,
        use_positional_encoding: bool = False,
    ) -> None:
        super().__init__()
        initial_encoding = encoders[0]

        # Module names below are kept as in the original code, so older saved
        # models still load.
        self.normalization = nn.LayerNorm(feature_dim)
        # Project the 258 keypoint values of each frame to the model width.
        self.cordinate_encoder = nn.Linear(feature_dim, initial_encoding)

        # Off by default: the reported runs did not use it (it was commented out).
        # Without it the encoder does not see frame order (see README).
        self.positional_encoder = (
            PositionalEncoder(
                d_model=initial_encoding, max_len=max_sequence_length, dropout=dropout_p
            )
            if use_positional_encoding
            else None
        )

        self.transformer_encoder = TransformerEncoder(
            encoding_dimensions=encoders,
            num_heads=num_heads,
            expansion=expansion,
            dropout_p=dropout_p,
        )

        fcc = [encoders[-1]] + fcc
        self.linear = nn.Sequential(
            *[FFD(x, y, dropout_p) for x, y in zip(fcc[:-1], fcc[1:])],
            nn.Linear(fcc[-1], fcc[-1]),
        )

    def forward(self, x: Tensor) -> Tensor:
        # (B, S, 258) -> (B, S, D)
        x = self.cordinate_encoder(self.normalization(x))

        if getattr(self, "positional_encoder", None) is not None:
            x = self.positional_encoder(x)

        # (B, S, D) -> (B, S, D_last)
        x = self.transformer_encoder(x)

        # Max over all frames: (B, S, D_last) -> (B, D_last)
        x = einops.reduce(x, "b s feat -> b feat", "max")

        # (B, D_last) -> (B, fcc[-1])
        x = self.linear(x)

        # Unit length, so a dot product between two embeddings is cosine similarity.
        x = x / torch.linalg.norm(x, axis=-1, keepdim=True)

        return x


class PositionalEncoder(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )
        pe = torch.zeros(1, max_len, d_model)

        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: Tensor) -> Tensor:
        # scale the values
        out = x * math.sqrt(self.d_model)

        # add the positional encodings
        out = out + self.pe[:, : x.size(1)]

        # add dropouts
        out = self.dropout(out)

        return out


class TransformerEncoder(nn.Sequential):
    def __init__(
        self,
        encoding_dimensions: list[int],
        num_heads: int,
        expansion: float,
        dropout_p: float,
    ):
        assert (
            len(encoding_dimensions) > 1
        ), "Encoding dimension must have length greater then 1"
        super().__init__(
            *[
                TransformerEncoderBlock(
                    in_dim=encoding_dimensions[i],
                    out_dim=encoding_dimensions[i + 1],
                    num_heads=num_heads,
                    expansion=expansion,
                    dropout_p=dropout_p,
                )
                for i in range(len(encoding_dimensions) - 1)
            ]
        )


class TransformerEncoderBlock(nn.Sequential):
    """Pre-norm block: x + Attn(LN(x)), then x + FFN(LN(x)), then Linear(in -> out) + GELU."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int,
        expansion: float,
        dropout_p: float,
    ):
        super().__init__(
            ResidualConnection(
                nn.LayerNorm(in_dim),
                WrappedMultiheadAttention(embed_dim=in_dim, num_heads=num_heads),
                nn.Dropout(dropout_p),
            ),
            ResidualConnection(
                nn.LayerNorm(in_dim),
                AttentionFeedForwardBlock(
                    num_feat=in_dim, expansion=expansion, drop_p=dropout_p
                ),
                nn.Dropout(dropout_p),
            ),
            nn.Linear(in_features=in_dim, out_features=out_dim),
            nn.GELU(),
        )


class ResidualConnection(nn.Module):
    def __init__(self, *fns):
        super().__init__()
        self.fns = nn.Sequential(*fns)

    def forward(self, x):
        return x + self.fns(x)


class WrappedMultiheadAttention(nn.MultiheadAttention):
    def __init__(self, embed_dim, num_heads) -> None:
        super().__init__(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def forward(self, x):
        x, _ = super().forward(x, x, x, need_weights=False)  # self-attention
        return x


class AttentionFeedForwardBlock(nn.Sequential):
    def __init__(self, num_feat: int, expansion: float, drop_p: float = 0):
        super().__init__(
            nn.Linear(num_feat, int(num_feat * expansion)),
            nn.GELU(),
            nn.Linear(int(num_feat * expansion), num_feat),
            nn.Dropout(p=drop_p),
        )
