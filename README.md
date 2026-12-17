# Language Modeling from Scratch

A self-study project following [Stanford CS336, Spring 2026](https://cs336.stanford.edu/).
The goal is to build a tokenizer and a Transformer, train the model, then investigate
what changes when we vary compute, data quality, and post-training.

**Start here:** [Study and implementation plan](docs/study-plan.md). The first working
experiment is a byte bigram model. The five CS336 assignments are milestones ahead.

## Run the baseline

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the
repository root. The project pins Python 3.12 and uses CPU PyTorch on Linux and Windows.
No GPU, account, or dataset download is needed for the demo.

```sh
uv sync --locked
uv run --locked python -m lm_scratch.bigram
```

```text
Training pairs: 60 | Validation pairs: 23
Validation bits/byte | uniform: 8.000 | bigram: 2.442
```

[The model](src/lm_scratch/bigram.py) counts adjacent bytes. For each context byte,
it spreads one extra count evenly across all 256 possible next bytes. That gives
unseen pairs a nonzero probability. The score averages the negative base-2 log
probability of each prediction, starting at the second byte. Lower is better.
The tiny demo deliberately repeats phrases to make this effect visible.

To try your own small files, put separate training and validation texts under
`data/` (ignored by Git). Each file needs at least two bytes and is read into memory.

```sh
uv run --locked python -m lm_scratch.bigram --train data/train.txt --valid data/valid.txt
```

## Development

```sh
uv run --locked pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Keep implementation in `src/lm_scratch/`, small deterministic checks in `tests/`,
and experiment write-ups in `docs/`. Keep datasets, runs, and checkpoints local.
