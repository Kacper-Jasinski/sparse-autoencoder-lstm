import torch

from saelstm.autoencoder import (
    SparseAutoencoder,
)
from saelstm.snapshots import record_decoder_snapshots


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
