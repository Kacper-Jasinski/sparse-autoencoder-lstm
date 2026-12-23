"""Training of the sparse autoencoder."""

from typing import NamedTuple

import torch
from torch import Tensor

from saelstm.autoencoder import (
    SparseAutoencoder,
    SparseAutoencoderLoss,
    sparse_autoencoder_loss,
)


class EpochMetrics(NamedTuple):
    """Losses averaged over all samples in one epoch.

    Attributes:
        reconstruction_loss: Mean squared reconstruction error per sample.
        l1_norm: Mean L1 norm of h per sample, without l1_coefficient.
    """

    reconstruction_loss: float
    l1_norm: float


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
    batch: Tensor,
    l1_coefficient: float,
) -> SparseAutoencoderLoss:
    """Update the model once on one batch and return its loss with both parts."""

    output = model(batch)
    optimizer.zero_grad()
    losses = sparse_autoencoder_loss(
        x=batch,
        output=output,
        l1_coefficient=l1_coefficient,
    )
    losses.total_loss.backward()
    optimizer.step()
    model.normalize_decoder()

    return losses


def train_epoch(
    *,
    model: SparseAutoencoder,
    optimizer: torch.optim.Optimizer,
    X: Tensor,
    batch_size: int,
    l1_coefficient: float,
    generator: torch.Generator,
) -> EpochMetrics:
    """Train the model on every sample once and return the average losses."""

    reconstruction_sum = 0.0
    l1_sum = 0.0

    batches = make_batches(
        X=X,
        batch_size=batch_size,
        generator=generator
    )

    for batch in batches:
        losses = train_step(
            model=model,
            optimizer=optimizer,
            batch=batch,
            l1_coefficient=l1_coefficient,
        )

        # Losses are batch means and the last batch can be smaller,
        # so weight each one by the number of samples in the batch.
        reconstruction_sum += losses.reconstruction_loss.item() * len(batch)
        l1_sum += losses.l1_norm.item() * len(batch)

    return EpochMetrics(
        reconstruction_loss=reconstruction_sum / len(X),
        l1_norm=l1_sum / len(X),
    )
