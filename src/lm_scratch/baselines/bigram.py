"""A first baseline: predict the next byte from the previous byte alone.

Notes: docs/notes/bigram.md · Tests: tests/baselines/test_bigram.py
"""

import argparse
from pathlib import Path

import torch

VOCAB_SIZE = 256


def transitions(data: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """Return aligned context and target IDs, one pair per adjacent byte."""
    if len(data) < 2:
        raise ValueError("Need at least two bytes to form a transition")
    ids = torch.tensor(list(data), dtype=torch.long)
    return ids[:-1], ids[1:]


def fit(data: bytes) -> torch.Tensor:
    """Estimate P(next | current) with one uniform pseudo-observation per row."""
    current, target = transitions(data)
    # Pack each pair into a single index so bincount also counts repeated pairs.
    counts = torch.bincount(current * VOCAB_SIZE + target, minlength=VOCAB_SIZE**2)
    weights = counts.reshape(VOCAB_SIZE, VOCAB_SIZE) + 1 / VOCAB_SIZE
    return weights / weights.sum(dim=1, keepdim=True)


def bits_per_byte(probabilities: torch.Tensor, data: bytes) -> float:
    """Average surprisal in bits, conditioning on the first byte for free."""
    current, target = transitions(data)
    return -probabilities[current, target].log2().mean().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, help="Training file, read as raw bytes")
    parser.add_argument("--valid", type=Path, help="Held-out file, read as raw bytes")
    args = parser.parse_args()
    if args.train is None and args.valid is None:
        train = b"the cat sat on the mat. the dog sat on the rug. the cat ran.\n"
        valid = b"the dog ran to the mat.\n"
    elif args.train is None or args.valid is None:
        parser.error("provide both --train and --valid, or neither for the demo")
    else:
        train, valid = args.train.read_bytes(), args.valid.read_bytes()

    score = bits_per_byte(fit(train), valid)
    print(f"Training pairs: {len(train) - 1} | Validation pairs: {len(valid) - 1}")
    print(f"Validation bits/byte | uniform: 8.000 | bigram: {score:.3f}")


if __name__ == "__main__":
    main()
