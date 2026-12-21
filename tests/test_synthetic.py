import torch

from saelstm.synthetic import make_directions, sample_active_counts


def test_make_directions_shape():
    """Each feature must be one row with n_dimensions columns."""
    generator = torch.Generator().manual_seed(0)

    F = make_directions(n_features=5, n_dimensions=3, generator=generator)

    assert F.shape == (5, 3)


def test_make_directions_unit_length():
    """Each feature direction must have unit length."""
    generator = torch.Generator().manual_seed(0)

    F = make_directions(n_features=5, n_dimensions=3, generator=generator)

    lengths = torch.linalg.vector_norm(F, dim=1)
    torch.testing.assert_close(lengths, torch.ones(5))


def test_sample_active_counts_range():
    """Counts must cover the whole range, including both ends."""
    generator = torch.Generator().manual_seed(0)

    counts = sample_active_counts(
        n_samples=1000,
        min_active=2,
        max_active=4,
        generator=generator
    )

    assert counts.shape == (1000,)
    assert counts.unique().tolist() == [2, 3, 4]
