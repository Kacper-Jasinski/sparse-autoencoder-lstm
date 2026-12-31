"""Training of the sparse autoencoder."""

from typing import NamedTuple

import torch
from torch import Tensor

from saelstm.autoencoder import (
    SparseAutoencoder,
    SparseAutoencoderLosses,
    sparse_autoencoder_loss,
)


class EpochMetrics(NamedTuple):
    """Losses averaged over all samples in one epoch.

    Losses are collected during the epoch, while the weights change,
    so they can differ from the losses of the model after that epoch.

    Attributes:
        reconstruction_loss: Squared reconstruction error, summed over dimensions
            and averaged over samples.
        l1_norm: Mean L1 norm of z per sample, without l1_coefficient.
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

    order = torch.randperm(len(X), generator=generator)
    X_shuffled = X[order]
    batches = torch.split(X_shuffled, batch_size)

    return batches


def train_step(
    *,
    model: SparseAutoencoder,
    optimizer: torch.optim.Optimizer,
    batch: Tensor,
    l1_coefficient: float,
) -> SparseAutoencoderLosses:
    """Update the model once on one batch and return its losses."""

    output = model(batch)
    losses = sparse_autoencoder_loss(
        x=batch,
        output=output,
        l1_coefficient=l1_coefficient,
    )
    optimizer.zero_grad()
    losses.total_loss.backward()
    optimizer.step()
    model.normalize_decoder()

    return losses


def train_epoch(
    *,
    model: SparseAutoencoder,
    optimizer: torch.optim.Optimizer,
    X: Tensor,
    l1_coefficient: float,
    batch_size: int,
    generator: torch.Generator,
) -> EpochMetrics:
    """Train the model on every sample once and return the average losses."""

    reconstruction_sum = 0.0
    l1_sum = 0.0

    batches = make_batches(
        X=X,
        batch_size=batch_size,
        generator=generator,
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


def check_training_params(
    *,
    l1_coefficient: float,
    learning_rate: float,
    n_epochs: int,
    batch_size: int,
) -> None:
    """Check that the training parameters are valid.

    Raises:
        ValueError: If l1_coefficient, learning_rate, n_epochs
            or batch_size is invalid.
    """

    if n_epochs < 1 or batch_size < 1:
        raise ValueError(
            "n_epochs and batch_size must be positive integers, "
            f"got n_epochs={n_epochs}, batch_size={batch_size}"
        )

    if learning_rate <= 0:
        raise ValueError(
            "learning_rate must be positive, "
            f"got learning_rate={learning_rate}"
        )

    if l1_coefficient < 0:
        raise ValueError(
            "l1_coefficient must be non-negative, "
            f"got l1_coefficient={l1_coefficient}"
        )


def train_sparse_autoencoder(
    *,
    model: SparseAutoencoder,
    X: Tensor,
    l1_coefficient: float,
    learning_rate: float = 0.01,
    n_epochs: int = 60,
    batch_size: int = 256,
    seed: int = 0,
) -> list[EpochMetrics]:
    """Train a sparse autoencoder with the Adam optimizer.

    The model is changed in place. Decoder columns are rescaled to
    unit length before training and after every optimizer step.

    Args:
        model: Sparse autoencoder to train.
        X: Training samples, shape (n_samples, n_dimensions).
        l1_coefficient: Weight of the sparsity penalty.
        learning_rate: Step size of the optimizer.
        n_epochs: Number of passes over all samples.
        batch_size: Number of samples in one batch. The last batch
            can be smaller.
        seed: Seed of the local random generator that shuffles the samples.
            It does not affect the initial model weights.

    Returns:
        Metrics of each epoch, in training order.

    Raises:
        ValueError: If n_epochs, batch_size, learning_rate or
            l1_coefficient is invalid.
    """

    check_training_params(
        l1_coefficient=l1_coefficient,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
    )

    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    history = []

    # train_step normalizes the decoder only after the update,
    # so normalize it once before the first step.
    model.normalize_decoder()

    for _ in range(n_epochs):
        metrics = train_epoch(
            model=model,
            optimizer=optimizer,
            X=X,
            l1_coefficient=l1_coefficient,
            batch_size=batch_size,
            generator=generator,
        )
        history.append(metrics)

    return history
