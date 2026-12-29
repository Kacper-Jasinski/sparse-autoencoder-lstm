import torch

from saelstm.recovery import match_features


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
