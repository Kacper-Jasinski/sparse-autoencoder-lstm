"""Snapshots of the decoder weight during training."""

import torch
from torch import Tensor

from saelstm.autoencoder import SparseAutoencoder
from saelstm.training import (
    check_training_params,
    train_epoch,
)


def record_decoder_snapshots(
    *,
    model: SparseAutoencoder,
    X: Tensor,
    l1_coefficient: float,
    learning_rate: float = 0.01,
    n_epochs: int = 60,
    batch_size: int = 256,
    seed: int = 0,
) -> Tensor:
    """Train the model and record the decoder weight after each epoch.

    Decoder columns have unit length in every snapshot.
    The model is changed in place.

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
        Decoder weights, shape (n_epochs + 1, n_dimensions, n_neurons).
        The first snapshot is taken before training,
        so there is one more than n_epochs.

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
    model.normalize_decoder()
    snapshots = [model.decoder.weight.detach().clone()]

    for _ in range(n_epochs):
        train_epoch(
            model=model,
            optimizer=optimizer,
            X=X,
            l1_coefficient=l1_coefficient,
            batch_size=batch_size,
            generator=generator,
        )
        snapshots.append(model.decoder.weight.detach().clone())

    return torch.stack(snapshots)
