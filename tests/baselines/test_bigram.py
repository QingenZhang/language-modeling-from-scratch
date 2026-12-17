import math

import pytest
import torch

from lm_scratch.baselines.bigram import bits_per_byte, fit, transitions


def test_utf8_transitions_are_bytes():
    contexts, targets = transitions("Aé!".encode())
    assert contexts.tolist() == [65, 195, 169]
    assert targets.tolist() == [195, 169, 33]


@pytest.mark.parametrize("data", [b"", b"x"])
def test_requires_a_pair(data):
    with pytest.raises(ValueError, match="two bytes"):
        transitions(data)


def test_repeated_pairs_and_smoothing():
    probabilities = fit(b"ababa!")
    assert probabilities.shape == (256, 256)
    torch.testing.assert_close(probabilities.sum(dim=1), torch.ones(256))
    # Three transitions from 'a': twice to 'b', once to '!'.
    assert probabilities[ord("a"), ord("b")].item() == pytest.approx((2 + 1 / 256) / 4)
    assert probabilities[ord("a"), 255].item() == pytest.approx((1 / 256) / 4)
    torch.testing.assert_close(probabilities[255], torch.full((256,), 1 / 256))


def test_held_out_score_in_bits():
    probabilities = fit(b"ab")
    # a -> b has one observation, b -> a has an unseen context.
    expected = (-math.log2((1 + 1 / 256) / 2) + 8) / 2
    assert bits_per_byte(probabilities, b"aba") == pytest.approx(expected)
