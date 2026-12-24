import torch

from saelstm.autoencoder import SparseAutoencoder, sparse_autoencoder_loss
from saelstm.synthetic import generate_synthetic_data
from saelstm.training import train_sparse_autoencoder


def test_training_lowers_loss():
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
        n_epochs=5,
    )

    loss_after = sparse_autoencoder_loss(
        x=X,
        output=model(X),
        l1_coefficient=l1_coefficient,
    ).total_loss

    assert loss_after < loss_before

