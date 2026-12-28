"""Synthetic data for testing a sparse autoencoder."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize


class SyntheticData(NamedTuple):
    """Synthetic data with known features, where X = C @ F.

    Attributes:
        F: Feature directions with unit length, shape (n_features, n_dimensions).
        C: Sparse true latents, shape (n_samples, n_features).
        X: Data samples, shape (n_samples, n_dimensions).
    """

    F: Tensor
    C: Tensor
    X: Tensor


def make_directions(
    *,
    n_features: int,
    n_dimensions: int,
    generator: torch.Generator,
) -> Tensor:
    """Return random unit-length directions, shape (n_features, n_dimensions)."""

    directions = torch.randn(n_features, n_dimensions, generator=generator)
    return normalize(directions, dim=1)


def sample_active_counts(
    *,
    n_samples: int,
    min_active: int,
    max_active: int,
    generator: torch.Generator,
) -> Tensor:
    """Return the number of active features per sample, shape (n_samples,)."""

    return torch.randint(
        min_active,
        max_active + 1,
        size=(n_samples,),
        generator=generator,
    )


def make_active_mask(
    *,
    counts: Tensor,
    n_features: int,
    generator: torch.Generator,
) -> Tensor:
    """Return a boolean mask of active features, shape (n_samples, n_features)."""

    scores = torch.rand(len(counts), n_features, generator=generator)

    # Each row is a random permutation of 0..n_features-1,
    # so exactly counts[i] values in row i are below counts[i].
    permutation = scores.argsort(dim=1)
    return permutation < counts.unsqueeze(1)


def make_sparse_latents(
    *,
    mask: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """Return sparse true latents, shape (n_samples, n_features).

    Latents are in (0, 1] for active features and 0 for inactive ones.
    """

    # torch.rand returns values in [0, 1), so flip to get (0, 1]
    latents = 1 - torch.rand(mask.shape, generator=generator)
    return latents * mask


def generate_synthetic_data(
    *,
    n_features: int = 20,
    n_dimensions: int = 8,
    n_samples: int = 10_000,
    min_active: int = 2,
    max_active: int = 3,
    seed: int = 0,
) -> SyntheticData:
    """Generate samples that are sparse combinations of known features.

    Args:
        n_features: Number of feature directions.
        n_dimensions: Length of each feature direction.
        n_samples: Number of samples to generate.
        min_active: Minimum number of active features per sample.
        max_active: Maximum number of active features per sample, inclusive.
        seed: Seed of the local random generator for reproducibility.

    Returns:
        Feature directions F, sparse true latents C, and samples X = C @ F.

    Raises:
        ValueError: If any size or active feature range is invalid.
    """

    if n_samples < 1 or n_dimensions < 1:
        raise ValueError(
            "n_samples and n_dimensions must be positive integers, "
            f"got n_samples={n_samples}, n_dimensions={n_dimensions}"
        )
    if not 1 <= min_active <= max_active <= n_features:
        raise ValueError(
            "expected 1 <= min_active <= max_active <= n_features, "
            f"got min_active={min_active}, max_active={max_active}, "
            f"n_features={n_features}"
        )

    generator = torch.Generator().manual_seed(seed)

    F = make_directions(
        n_features=n_features,
        n_dimensions=n_dimensions,
        generator=generator,
    )

    counts = sample_active_counts(
        n_samples=n_samples,
        min_active=min_active,
        max_active=max_active,
        generator=generator,
    )

    mask = make_active_mask(
        counts=counts,
        n_features=n_features,
        generator=generator,
    )

    C = make_sparse_latents(
        mask=mask,
        generator=generator,
    )

    return SyntheticData(F=F, C=C, X=C @ F)
