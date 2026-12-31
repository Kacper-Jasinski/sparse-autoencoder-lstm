"""Plot how the decoder directions move toward the true features."""

import torch

from saelstm.autoencoder import SparseAutoencoder
from saelstm.snapshots import record_decoder_snapshots
from saelstm.synthetic import generate_synthetic_data


def main():
    """Compute the angles for both model seeds."""

    data = generate_synthetic_data(
        n_features=3,
        n_dimensions=2,
        n_samples=2000,
        min_active=1,
        max_active=2,
        seed=0,
    )

    feature_angles = compute_angles(x=data.F[:, 0], y=data.F[:, 1])

    angles_seed_3 = compute_neuron_angles(X=data.X, model_seed=3)
    print(angles_seed_3[0])
    print(angles_seed_3[-1])

    angles_seed_8 = compute_neuron_angles(X=data.X, model_seed=8)
    print(angles_seed_8[0])
    print(angles_seed_8[-1])


def compute_angles(x, y):
    """Return the angles of 2D arrows in degrees, from 0 to 360."""

    radians = torch.atan2(y, x)
    degrees = torch.rad2deg(radians)

    return degrees % 360


def compute_neuron_angles(X, model_seed):
    """Train a model and return its neuron angles after each epoch."""

    torch.manual_seed(model_seed)

    model = SparseAutoencoder(n_dimensions=2, n_features=3)

    snapshots = record_decoder_snapshots(
        model=model,
        X=X,
        l1_coefficient=0.3,
        learning_rate=0.01,
        n_epochs=200,
        batch_size=256,
        seed=0,
    )

    neuron_angles = compute_angles(x=snapshots[:, 0, :], y=snapshots[:, 1, :])

    return neuron_angles


if __name__ == "__main__":
    main()
