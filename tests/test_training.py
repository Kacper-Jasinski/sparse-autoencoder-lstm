import copy

import pytest
import torch

from saelstm.autoencoder import SparseAutoencoder, sparse_autoencoder_loss
from saelstm.synthetic import generate_synthetic_data
from saelstm.training import train_sparse_autoencoder


def test_train_sparse_autoencoder_lowers_loss():
    """The loss on the training data must be lower after training."""

    torch.manual_seed(0)
    n_dimensions = 8
    n_features = 20
    l1_coefficient = 0.3

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=500,
    ).X

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    loss_before = sparse_autoencoder_loss(
        x=X,
        output=model(X),
        l1_coefficient=l1_coefficient,
    ).total_loss

    train_sparse_autoencoder(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
    )

    loss_after = sparse_autoencoder_loss(
        x=X,
        output=model(X),
        l1_coefficient=l1_coefficient,
    ).total_loss

    assert loss_after < loss_before


def test_train_sparse_autoencoder_keeps_unit_length_decoder_columns():
    """Each decoder column must have unit length after training."""

    torch.manual_seed(0)
    n_dimensions = 8
    n_features = 20
    l1_coefficient = 0.3

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=500,
    ).X

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    train_sparse_autoencoder(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
    )

    column_lengths = torch.linalg.vector_norm(model.decoder.weight, dim=0)

    torch.testing.assert_close(column_lengths, torch.ones(n_features))


def test_train_sparse_autoencoder_same_seed_gives_same_weights():
    """The same seed must give identical weights."""

    torch.manual_seed(0)
    n_dimensions = 8
    n_features = 20
    l1_coefficient = 0.3
    seed = 1

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=500,
    ).X

    model1 = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    model2 = copy.deepcopy(model1)

    train_sparse_autoencoder(
        model=model1,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
        seed=seed,
    )

    train_sparse_autoencoder(
        model=model2,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
        seed=seed,
    )

    assert torch.equal(model1.encoder.weight, model2.encoder.weight)
    assert torch.equal(model1.decoder.weight, model2.decoder.weight)


def test_train_sparse_autoencoder_different_seed_gives_different_weights():
    """Different seeds must give different weights."""

    torch.manual_seed(0)
    n_dimensions = 8
    n_features = 20
    l1_coefficient = 0.3
    seed1 = 1
    seed2 = 2

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=500,
    ).X

    model1 = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    model2 = copy.deepcopy(model1)

    train_sparse_autoencoder(
        model=model1,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
        seed=seed1,
    )

    train_sparse_autoencoder(
        model=model2,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
        seed=seed2,
    )

    assert not torch.equal(model1.encoder.weight, model2.encoder.weight)
    assert not torch.equal(model1.decoder.weight, model2.decoder.weight)


def test_train_sparse_autoencoder_keeps_global_rng_state():
    """Training must not change the global random generator state."""

    n_dimensions = 8
    n_features = 20
    l1_coefficient = 0.3

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=500,
    ).X

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    state_before = torch.get_rng_state()

    train_sparse_autoencoder(
        model=model,
        X=X,
        l1_coefficient=l1_coefficient,
        n_epochs=5,
    )

    assert torch.equal(torch.get_rng_state(), state_before)


@pytest.mark.parametrize(
    "invalid_params",
    [
        {"n_epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0.0},
        {"l1_coefficient": -0.1},
    ],
)
def test_train_sparse_autoencoder_rejects_invalid_params(invalid_params):
    """Invalid parameters must raise a ValueError."""

    n_dimensions = 8
    n_features = 20

    X = generate_synthetic_data(
        n_features=n_features,
        n_dimensions=n_dimensions,
        n_samples=10,
    ).X

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    with pytest.raises(ValueError):
        train_sparse_autoencoder(
            model=model,
            X=X,
            **invalid_params,
        )
