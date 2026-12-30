"""Check whether the model recovers the true features."""

from typing import NamedTuple

from torch import Tensor
from torch.nn.functional import normalize


class FeatureMatches(NamedTuple):
    """Best matching neuron for each true feature.

    A feature that the model did not recover also gets a neuron,
    so check best_cosines before using best_neurons.
    Two features can share the same neuron. If both cosines are high,
    the neuron is polysemantic and should not be named after one feature.

    Attributes:
        best_cosines: Highest cosine similarity of each feature, shape (n_features,).
        best_neurons: Index of the neuron with that similarity, shape (n_features,).
    """

    best_cosines: Tensor
    best_neurons: Tensor


def match_features(
    *,
    F: Tensor,
    decoder_weight: Tensor,
) -> FeatureMatches:
    """Find the most similar neuron for each true feature.

    Args:
        F: Feature directions with unit length, shape (n_features, n_dimensions).
        decoder_weight: Learned feature directions, one per column,
            shape (n_dimensions, n_neurons). Columns can have any length
            and are normalized inside the function.

    Returns:
        The best cosine similarity and neuron index for each feature.
    """

    decoder_directions = normalize(decoder_weight, dim=0)
    cosines = F @ decoder_directions.detach()  # (n_features, n_neurons)

    best_cosines, best_neurons = cosines.max(dim=1)

    return FeatureMatches(best_cosines=best_cosines, best_neurons=best_neurons)


def count_recovered_features(
    *,
    best_cosines: Tensor,
    threshold: float,
) -> int:
    """Return the number of features with best cosine above the threshold."""

    is_recovered = best_cosines > threshold

    return is_recovered.sum().item()
