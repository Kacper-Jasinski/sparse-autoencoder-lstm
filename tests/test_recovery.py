import torch

from saelstm.recovery import (
    match_features,
    count_recovered_features,
)
from saelstm.synthetic import make_directions


def test_match_features_matches_manual_computation():
    """Best cosines and neurons must match values computed by hand."""

    F = torch.tensor([[1, 0],
                      [0, 1],
                      [-0.8, 0.6]])

    decoder_weight = torch.tensor([[0.28, 0.96, 0.6],
                                   [0.96, 0.28, 0.8]])

    expected_cosines = torch.tensor([0.96, 0.96, 0.352])
    expected_neurons = torch.tensor([1, 0, 0])

    matches = match_features(F=F, decoder_weight=decoder_weight)

    torch.testing.assert_close(matches.best_cosines, expected_cosines)
    assert matches.best_neurons.tolist() == expected_neurons.tolist()


def test_match_features_finds_reordered_features():
    """Each feature must be found when the neurons are in a different order."""

    F = torch.tensor([[1, 0],
                      [0, 1],
                      [-0.8, 0.6]])

    threshold = 0.9
    expected_neurons = torch.tensor([1, 2, 0])

    order = torch.tensor([2, 0, 1])
    decoder_weight = F[order].T

    matches = match_features(F=F, decoder_weight=decoder_weight)

    n_recovered = count_recovered_features(
        best_cosines=matches.best_cosines,
        threshold=threshold,
    )

    assert n_recovered == 3
    assert matches.best_neurons.tolist() == expected_neurons.tolist()


def test_match_features_returns_one_match_per_feature():
    """The result must have one value per feature, not per neuron."""

    generator = torch.Generator().manual_seed(0)
    n_features = 3
    n_neurons = 5
    n_dimensions = 2

    F = make_directions(
        n_features=n_features,
        n_dimensions=n_dimensions,
        generator=generator,
    )

    decoder_weight = make_directions(
        n_features=n_neurons,
        n_dimensions=n_dimensions,
        generator=generator,
    ).T

    matches = match_features(F=F, decoder_weight=decoder_weight)

    assert matches.best_cosines.shape == (n_features,)
    assert matches.best_neurons.shape == (n_features,)


def test_count_recovered_features_counts_only_values_above_threshold():
    """Only features with best cosine above the threshold must be counted."""

    best_cosines = torch.tensor([0.96, 0.96, 0.352])
    threshold = 0.9

    n_recovered = count_recovered_features(
        best_cosines=best_cosines,
        threshold=threshold,
    )

    assert n_recovered == 2


def test_match_features_ignores_decoder_column_length():
    """Scaling decoder columns must not change the best cosines or the best neurons."""

    F = torch.tensor([[1, 0],
                      [0, 1],
                      [-0.8, 0.6]])

    decoder_weight = torch.tensor([[0.28, 0.96, 0.6],
                                   [0.96, 0.28, 0.8]])

    expected_cosines = torch.tensor([0.96, 0.96, 0.352])
    expected_neurons = torch.tensor([1, 0, 0])

    scales = torch.tensor([2, 0.3, 5])

    matches = match_features(F=F, decoder_weight=decoder_weight * scales)

    torch.testing.assert_close(matches.best_cosines, expected_cosines)
    assert matches.best_neurons.tolist() == expected_neurons.tolist()
