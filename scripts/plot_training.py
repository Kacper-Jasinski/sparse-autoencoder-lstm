"""Plot how the decoder directions move toward the true features.

Run the script from the repository root, because the plot is saved
to a relative path, images/training_angles.png.
"""

import matplotlib.pyplot as plt
import torch

from saelstm.autoencoder import SparseAutoencoder
from saelstm.snapshots import record_decoder_snapshots
from saelstm.synthetic import generate_synthetic_data


def main():
    """Compute and plot the angles for both model seeds."""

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
    angles_seed_8 = compute_neuron_angles(X=data.X, model_seed=8)

    fig, axes = plt.subplots(
        ncols=2,
        figsize=(12, 5),
        sharey=True,
        layout="constrained",
    )

    plot_angles(
        ax=axes[0],
        neuron_angles=angles_seed_3,
        feature_angles=feature_angles,
        title="Model seed 3",
    )

    plot_angles(
        ax=axes[1],
        neuron_angles=angles_seed_8,
        feature_angles=feature_angles,
        title="Model seed 8",
    )

    axes[0].set_ylabel("Angle (°)")
    for i, feature_angle in enumerate(feature_angles):
        axes[1].text(212, feature_angle, f"feature {i}", va="center")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)

    fig.savefig("images/training_angles.png", bbox_inches="tight")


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


def plot_angles(ax, neuron_angles, feature_angles, title):
    """Draw the neuron angles and the true feature angles."""

    ax.plot(neuron_angles, label=["neuron 0", "neuron 1", "neuron 2"])
    ax.set_xlabel("Epoch")
    ax.set_title(title)

    for feature_angle in feature_angles:
        ax.axhline(y=feature_angle, color="gray", linestyle="--")


if __name__ == "__main__":
    main()
