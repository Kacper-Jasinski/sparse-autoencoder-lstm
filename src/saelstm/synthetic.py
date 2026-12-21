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
