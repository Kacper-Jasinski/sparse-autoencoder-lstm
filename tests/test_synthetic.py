import pytest
import torch

from saelstm.synthetic import (
    make_directions,
    sample_active_counts,
    make_active_mask,
    make_sparse_latents,
    generate_synthetic_data,
)


def test_make_directions_shape():
    """Each feature must be one row with n_dimensions columns."""
    generator = torch.Generator().manual_seed(0)

    F = make_directions(
        n_features=5,
        n_dimensions=3,
        generator=generator
    )

    assert F.shape == (5, 3)


def test_make_directions_unit_length():
    """Each feature direction must have unit length."""
    generator = torch.Generator().manual_seed(0)

    F = make_directions(
        n_features=5,
        n_dimensions=3,
        generator=generator
    )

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


def test_make_active_mask_matches_counts():
    """Each sample must have exactly the requested number of active features."""

    generator = torch.Generator().manual_seed(0)
    counts = torch.tensor([2, 3, 2, 3])

    mask = make_active_mask(
        counts=counts,
        n_features=5,
        generator=generator
    )

    assert mask.shape == (4, 5)
    assert mask.sum(dim=1).tolist() == counts.tolist()


def test_make_sparse_latents_positive_only_where_active():
    """Active features must have positive latents, all others must be zero."""

    generator = torch.Generator().manual_seed(0)
    mask = torch.tensor([
        [True, False, True],
        [False, True, True],
    ])

    C = make_sparse_latents(
        mask=mask,
        generator=generator
    )

    assert C.shape == mask.shape
    assert (C[mask] > 0).all()
    assert (C[~mask] == 0).all()


def test_generate_synthetic_data_shapes():
    """F, C and X must have the correct shapes."""

    data = generate_synthetic_data(
        n_features=5,
        n_dimensions=3,
        n_samples=10
    )

    assert data.F.shape == (5, 3)
    assert data.C.shape == (10, 5)
    assert data.X.shape == (10, 3)


def test_generate_synthetic_data_x_is_weighted_sum_of_features():
    """Each sample must be a weighted sum of the feature directions."""

    data = generate_synthetic_data(
        n_features=5,
        n_dimensions=3,
        n_samples=10
    )

    expected = sum(data.C[0, i] * data.F[i] for i in range(data.F.shape[0]))
    torch.testing.assert_close(data.X[0], expected)


def test_generate_synthetic_data_same_seed_gives_same_data():
    """The same seed must give identical data."""

    data1 = generate_synthetic_data(
        n_samples=10,
        seed=1
    )

    data2 = generate_synthetic_data(
        n_samples=10,
        seed=1
    )

    assert torch.equal(data1.F, data2.F)
    assert torch.equal(data1.C, data2.C)
    assert torch.equal(data1.X, data2.X)


def test_generate_synthetic_data_different_seed_gives_different_data():
    """Different seeds must give different data."""

    data1 = generate_synthetic_data(
        n_samples=10,
        seed=1
    )

    data2 = generate_synthetic_data(
        n_samples=10,
        seed=2
    )

    assert not torch.equal(data1.F, data2.F)
    assert not torch.equal(data1.C, data2.C)
    assert not torch.equal(data1.X, data2.X)


def test_generate_synthetic_data_keeps_global_rng_state():
    """Generating data must not change the global random generator state."""

    state_before = torch.get_rng_state()

    generate_synthetic_data(
        n_samples=10,
    )

    assert torch.equal(torch.get_rng_state(), state_before)


@pytest.mark.parametrize(
    "invalid_params",
    [
        {"min_active": 0},
        {"min_active": 5, "max_active": 2},
        {"max_active": 21},
        {"n_samples": 0},
        {"n_dimensions": 0},
    ],
)
def test_generate_synthetic_data_rejects_invalid_params(invalid_params):
    """Invalid parameters must raise a ValueError."""

    with pytest.raises(ValueError):
        generate_synthetic_data(**invalid_params)
