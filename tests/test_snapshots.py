import copy

import torch

from saelstm.autoencoder import (
    SparseAutoencoder,
)
from saelstm.snapshots import record_decoder_snapshots
from saelstm.training import train_sparse_autoencoder


def test_record_decoder_snapshots_shape():
    """Decoder snapshots must have the documented shape."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    n_samples = 50
    l1_coefficient = 0.3

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_neurons,
    )

    X = torch.randn(n_samples, n_dimensions, generator=generator)
    snapshots = record_decoder_snapshots(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=n_epochs,
    )

    assert snapshots.shape == (n_epochs + 1, n_dimensions, n_neurons)


def test_record_decoder_snapshots_change_during_training():
    """No earlier snapshot must be equal to the last one."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    n_samples = 50
    l1_coefficient = 0.3

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_neurons,
    )


    X = torch.randn(n_samples, n_dimensions, generator=generator)
    snapshots = record_decoder_snapshots(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=n_epochs,
    )

    for snapshot in snapshots[:-1]:
        assert not torch.equal(snapshot, snapshots[-1])


def test_record_decoder_snapshots_matches_train_sparse_autoencoder():
    """Recording snapshots must not change the training result."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    batch_size = 16
    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    n_samples = 50
    l1_coefficient = 0.3
    learning_rate = 0.02
    seed = 1

    model_record = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_neurons,
    )
    model_train = copy.deepcopy(model_record)

    X = torch.randn(n_samples, n_dimensions, generator=generator)

    snapshots = record_decoder_snapshots(
        model=model_record,
        X=X,
        l1_coefficient=l1_coefficient,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        seed=seed,
    )

    train_sparse_autoencoder(
        model=model_train,
        X=X,
        l1_coefficient=l1_coefficient,
        learning_rate=learning_rate,
        n_epochs=n_epochs,
        batch_size=batch_size,
        seed=seed,
    )

    assert torch.equal(snapshots[-1], model_train.decoder.weight)
