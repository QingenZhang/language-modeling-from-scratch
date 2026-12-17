# Experiments

Each experiment answers one question by varying one factor. The full list, with
variables and metrics, is in the [build plan](../docs/build-plan.md#experiments).

## Layout

```text
experiments/eNN-<slug>/
├── README.md        question, hypothesis, setup, results, conclusion
├── <arm>.toml       one config per arm; arms differ in exactly one field
└── results/         small committed outputs: summary.csv, plots (*.png)
```

Raw logs and checkpoints go to `runs/` (ignored by Git). Commit only what a reader needs
to check the conclusion. Start from [`_template/`](_template/README.md).

## Protocol

- Write the question and hypothesis **before** running.
- For every run, record the Git commit, command, seed, hardware, data split, tokenizer
  and compute budget. The training script writes most of these into the run's log.
- Vary one factor at a time. Use at least two seeds per arm and report the spread.
- Compare per-token losses only between runs with the same tokenizer. Across tokenizers,
  divide total negative log₂ probability by the number of original bytes scored (bits
  per byte), on the same held-out text.
- Link the result from the component's note, so the claim and its evidence are one
  click apart.

## Index

| ID | Question | Status |
| --- | --- | --- |
| E1 | Why scale attention by 1/√d_k? | planned |
| E2 | RMSNorm versus LayerNorm | planned |
| E3 | Learning-rate schedule and convergence | planned |
| E4 | Width versus depth at equal compute | planned |
| E5 | Cached versus uncached inference | planned |
| E6 | Predicted versus measured training memory | planned |
| E7 | Two-process data parallelism | planned |
| E8 | Data quality (optional) | planned |
