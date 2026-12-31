import copy

import pytest
import torch

from saelstm.autoencoder import SparseAutoencoder
from saelstm.snapshots import record_decoder_snapshots
from saelstm.training import train_sparse_autoencoder


def make_data_and_model(
    *,
    n_dimensions: int,
    n_neurons: int,
):
    """Return training data and a new model, using a fixed seed."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    n_samples = 50

    X = torch.randn(n_samples, n_dimensions, generator=generator)

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_neurons,
    )

    return X, model


def test_record_decoder_snapshots_shape():
    """Decoder snapshots must have the documented shape."""

    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    l1_coefficient = 0.3

    X, model = make_data_and_model(
        n_dimensions=n_dimensions,
        n_neurons=n_neurons,
    )

    snapshots = record_decoder_snapshots(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=n_epochs,
    )

    assert snapshots.shape == (n_epochs + 1, n_dimensions, n_neurons)


def test_record_decoder_snapshots_change_during_training():
    """No earlier snapshot must be equal to the last one."""

    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    l1_coefficient = 0.3

    X, model = make_data_and_model(
        n_dimensions=n_dimensions,
        n_neurons=n_neurons,
    )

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

    batch_size = 16
    n_dimensions = 2
    n_epochs = 4
    n_neurons = 3
    l1_coefficient = 0.3
    learning_rate = 0.02
    seed = 1

    X, model_record = make_data_and_model(
        n_dimensions=n_dimensions,
        n_neurons=n_neurons,
    )
    model_train = copy.deepcopy(model_record)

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



@pytest.mark.parametrize(
    "invalid_params",
    [
        {"n_epochs": 0, "l1_coefficient": 0.3},
        {"batch_size": 0, "l1_coefficient": 0.3},
        {"learning_rate": 0.0, "l1_coefficient": 0.3},
        {"l1_coefficient": -0.1},
    ],
)
def test_record_decoder_snapshots_rejects_invalid_params(invalid_params):
    """Invalid parameters must raise a ValueError."""

    n_dimensions = 2
    n_neurons = 3

    X, model = make_data_and_model(n_neurons=n_neurons, n_dimensions=n_dimensions)

    with pytest.raises(ValueError):
        record_decoder_snapshots(
            model=model,
            X=X,
            **invalid_params,
        )
