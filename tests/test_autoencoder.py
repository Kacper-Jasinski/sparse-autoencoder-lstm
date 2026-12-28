import torch

from saelstm.autoencoder import (
    SparseAutoencoder,
    SparseAutoencoderOutput,
    sparse_autoencoder_loss,
)


def test_sparse_autoencoder_output_shapes():
    """z and x_hat must have the documented shapes."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    n_samples = 4
    n_dimensions = 3
    n_features = 5

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    x = torch.randn(n_samples, n_dimensions, generator=generator)
    output = model(x)

    assert output.z.shape == (n_samples, n_features)
    assert output.x_hat.shape == (n_samples, n_dimensions)


def test_sparse_autoencoder_latents_are_non_negative():
    """Latents z must be non-negative for any input."""

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)

    n_samples = 100
    n_dimensions = 3
    n_features = 5

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    x = torch.randn(n_samples, n_dimensions, generator=generator)
    output = model(x)

    assert (output.z >= 0).all()


def test_sparse_autoencoder_loss_matches_manual_computation():
    """The loss must match a value computed by hand."""

    x = torch.tensor([[1.0, 2.0, 0.0], [0.0, 1.0, 1.0]])
    x_hat = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    z = torch.tensor([[1.0, 0.0, 2.0, 0.0], [0.0, 0.0, 0.0, 3.0]])
    output = SparseAutoencoderOutput(z=z, x_hat=x_hat)

    losses = sparse_autoencoder_loss(
        x=x,
        output=output,
        l1_coefficient=0.5,
    )

    # reconstruction 2.5 + 0.5 * L1 3 = 4.0
    torch.testing.assert_close(losses.total_loss, torch.tensor(4.0))
    torch.testing.assert_close(losses.reconstruction_loss, torch.tensor(2.5))
    torch.testing.assert_close(losses.l1_norm, torch.tensor(3.0))


def test_normalize_decoder_gives_unit_length_columns():
    """Each decoder column must have unit length after normalization."""

    torch.manual_seed(0)

    n_dimensions = 3
    n_features = 5

    model = SparseAutoencoder(
        n_dimensions=n_dimensions,
        n_features=n_features,
    )

    model.normalize_decoder()

    weight = model.decoder.weight
    column_lengths = torch.linalg.vector_norm(weight, dim=0)

    torch.testing.assert_close(column_lengths, torch.ones(n_features))
