"""Training of the sparse autoencoder."""

import torch
from torch import Tensor

from saelstm.autoencoder import (
    SparseAutoencoder,
    SparseAutoencoderLoss,
    sparse_autoencoder_loss,
)


def make_batches(
    *,
    X: Tensor,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[Tensor, ...]:
    """Return the samples in random order, split into batches."""

    order = torch.randperm(X.shape[0], generator=generator)
    X_shuffled = X[order]
    batches = torch.split(X_shuffled, batch_size)

    return batches


def train_step(
    *,
    model: SparseAutoencoder,
    optimizer: torch.optim.Optimizer,
    x: Tensor,
    l1_coefficient: float,
) -> SparseAutoencoderLoss:
    """Update the model once on one batch and return its loss with both parts."""

    output = model(x)
    optimizer.zero_grad()
    losses = sparse_autoencoder_loss(
        x=x,
        output=output,
        l1_coefficient=l1_coefficient,
    )
    losses.total_loss.backward()
    optimizer.step()
    model.normalize_decoder()

    return losses
