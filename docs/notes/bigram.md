# Byte bigram baseline

Code: [`src/lm_scratch/baselines/bigram.py`](../../src/lm_scratch/baselines/bigram.py) ·
Tests: [`tests/baselines/test_bigram.py`](../../tests/baselines/test_bigram.py) ·
Next: [Study §0.1 Byte-pair encoding](../study-plan.md#01-byte-pair-encoding)

## What it does

The model counts adjacent bytes. For each context byte, it spreads one extra count
evenly across all 256 possible next bytes, which gives unseen pairs a nonzero
probability. The score averages the negative base-2 log probability of each prediction,
starting at the second byte. Lower is better.

```sh
uv run --locked python -m lm_scratch.baselines.bigram
```

```text
Training pairs: 60 | Validation pairs: 23
Validation bits/byte | uniform: 8.000 | bigram: 2.442
```

The tiny demo deliberately repeats phrases to make the effect visible. To try your own
files, put separate training and validation texts under `data/` (ignored by Git). Each
file needs at least two bytes and is read into memory.

```sh
uv run --locked python -m lm_scratch.baselines.bigram --train data/train.txt --valid data/valid.txt
```

## Why bits per byte

A uniform predictor spends eight bits on every byte, because log₂(256) = 8. Bits per byte
does not depend on the tokenizer, so it stays comparable when later models switch to BPE.

## Exercises

1. Predict what happens when training on `ab` and scoring `aba`. Which context was never
   observed on the left side of a training pair?
2. Check your calculation against
   [the held-out score test](../../tests/baselines/test_bigram.py).
3. Train on two samples of the same text genre, then change only the validation genre.
   Record the scores and the number of predictions. What does a one-byte context miss?
