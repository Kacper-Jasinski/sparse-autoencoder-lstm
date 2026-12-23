"""Sparse autoencoder model and its loss function."""

from typing import NamedTuple

import torch
from torch import nn
from torch import Tensor
from torch.nn.functional import normalize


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
    then reconstructs the input from h.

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
        """Encode x into the code h and reconstruct x from h.

        Args:
            x: Input samples, shape (n_samples, n_dimensions).

        Returns:
            The code h and the reconstructed input x_hat.
        """

        h = torch.relu(self.encoder(x))
        x_hat = self.decoder(h)

        return SparseAutoencoderOutput(h=h, x_hat=x_hat)

    def normalize_decoder(self) -> None:
        """Rescale each column of the decoder weight to length 1.

        Without this, the model could make h smaller and the decoder weight
        larger, which lowers the L1 penalty without making h sparser.
        """

        with torch.no_grad():
            normalized_weight = normalize(self.decoder.weight, dim=0)
            self.decoder.weight.copy_(normalized_weight)


class SparseAutoencoderLoss(NamedTuple):
    """Loss of the sparse autoencoder and its two parts.

    Attributes:
        total_loss: Value to minimize, shape ().
        reconstruction_loss: Squared reconstruction error, shape ().
        l1_norm: L1 norm of h, without l1_coefficient, shape ().
    """

    total_loss: Tensor
    reconstruction_loss: Tensor
    l1_norm: Tensor


def sparse_autoencoder_loss(
    *,
    x: Tensor,
    output: SparseAutoencoderOutput,
    l1_coefficient: float,
) -> SparseAutoencoderLoss:
    """Return the sparse autoencoder loss.

    The loss is the squared reconstruction error plus l1_coefficient
    times the L1 norm of h. Both parts are summed within each sample
    and averaged over samples.

    Args:
        x: Input samples, shape (n_samples, n_dimensions).
        output: Model output for x.
        l1_coefficient: Weight of the sparsity penalty.

    Returns:
        The loss and its two parts, each as a tensor of shape ().
    """

    squared_error = (x - output.x_hat) ** 2  # (n_samples, n_dimensions)
    error_per_sample = squared_error.sum(dim=1)  # (n_samples,)
    reconstruction_loss = error_per_sample.mean()  # ()

    l1_per_sample = output.h.abs().sum(dim=1)  # (n_samples,)
    l1_norm = l1_per_sample.mean()  # ()
    l1_loss = l1_coefficient * l1_norm  # ()

    total_loss = reconstruction_loss + l1_loss

    return SparseAutoencoderLoss(
        total_loss=total_loss,
        reconstruction_loss=reconstruction_loss,
        l1_norm=l1_norm,
    )
