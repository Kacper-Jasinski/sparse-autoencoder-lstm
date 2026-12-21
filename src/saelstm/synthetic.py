"""Synthetic data for testing a sparse autoencoder."""

from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn.functional import normalize


class SyntheticData(NamedTuple):
    """Synthetic data with known features, where X = C @ F.

    Attributes:
        F: Feature directions with unit length, shape (n_features, n_dimensions).
        C: Sparse feature weights, shape (n_samples, n_features).
        X: Data samples, shape (n_samples, n_dimensions).
    """

    F: Tensor
    C: Tensor
    X: Tensor


def make_directions(
    n_features: int,
    n_dimensions: int,
    generator: torch.Generator
) -> Tensor:
    """Return random unit-length feature directions, shape (n_features, n_dimensions)."""

    directions = torch.randn(n_features, n_dimensions, generator=generator)
    return normalize(directions, dim=1)


def sample_active_counts(
    n_samples: int,
    min_active: int,
    max_active: int,
    generator: torch.Generator
) -> Tensor:
    """Return the number of active features per sample, shape (n_samples,)."""

    return torch.randint(
        min_active,
        max_active + 1,
        size=(n_samples,),
        generator=generator
    )


def make_active_mask(
    counts: Tensor,
    n_features: int,
    generator: torch.Generator
) -> Tensor:
    """Return a boolean mask of active features, shape (n_samples, n_features)."""

    scores = torch.rand(len(counts), n_features, generator=generator)
    order = scores.argsort(dim=1)
    return order < counts.unsqueeze(1)


def sample_weights(
    mask: Tensor,
    generator: torch.Generator
) -> Tensor:
    """Return weights in (0, 1] for active features and 0 for inactive features, shape (n_samples, n_features)."""

    # torch.rand returns values in [0, 1), so flip to get (0, 1]
    weights = 1 - torch.rand(mask.shape, generator=generator)
    return weights * mask
