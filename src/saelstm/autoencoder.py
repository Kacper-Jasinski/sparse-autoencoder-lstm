"""Sparse Autoencoder for LSTM."""

from typing import NamedTuple

import torch
from torch import nn
from torch import Tensor


class SparseAutoencoderOutput(NamedTuple):
    """Output of the sparse autoencoder.

    Attributes:
        h: Sparse, non-negative code, shape (n_samples, n_features).
        x_hat: Reconstructed input, shape (n_samples, n_dimensions).
    """

    h: Tensor
    x_hat: Tensor


class SparseAutoencoder(nn.Module):
    """Sparse autoencoder that finds features in its input.

    Encodes each input sample into a sparse, non-negative code h,
    then decodes the input from h.

    Args:
        n_dimensions: Number of values in each input sample.
        n_features: Size of the code vector, which is the number of
            features the model can represent.

    Attributes:
        encoder: Linear layer from the input to the code h,
            weight shape (n_features, n_dimensions).
        decoder: Linear layer from the code h to the output,
            weight shape (n_dimensions, n_features). Column j of its weight is
            the direction of feature j.
    """

    def __init__(
        self,
        *,
        n_dimensions: int,
        n_features: int,
    ) -> None:
        super().__init__()

        # Encoder bias works as a threshold that lets ReLU cut weak, false signals.
        self.encoder = nn.Linear(
            in_features=n_dimensions,
            out_features=n_features,
            bias=True,
        )

        # Decoder bias can learn a constant offset shared by all samples.
        self.decoder = nn.Linear(
            in_features=n_features,
            out_features=n_dimensions,
            bias=True,
        )

    def forward(
        self,
        x: Tensor,
    ) -> SparseAutoencoderOutput:
        """Encode x into the code h and decode x from h.

        Args:
            x: Input samples, shape (n_samples, n_dimensions).

        Returns:
            The code h and the reconstructed input x_hat.
        """

        h = torch.relu(self.encoder(x))
        x_hat = self.decoder(h)

        return SparseAutoencoderOutput(h=h, x_hat=x_hat)
