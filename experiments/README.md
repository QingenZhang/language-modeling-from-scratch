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

### CS336 Assignment 1 experiments

The A1 handout's own training experiments (§7), run on one RTX 3090 with the A1 code. They are not
E1–E8: they share some components but vary different factors. Each has one seed per arm, so small
gaps are not separated from seed noise. These runs used A1's command-line flags, not TOML configs;
each README gives the command.

| Folder | Question | Headline |
| --- | --- | --- |
| [a1-lr-sweep](a1-lr-sweep/README.md) | Best peak LR and the edge of stability | best 3e-3 (flat to 5e-3), edge ~3e-2; full run valid 1.335 |
| [a1-batch-size](a1-batch-size/README.md) | Batch size at a fixed token budget | B=128 best and GPU-saturating; B≥384 doesn't fit in 24 GB |
| [a1-ablations](a1-ablations/README.md) | No norm, post-norm, NoPE, SiLU vs SwiGLU | removing the norm diverges at lr 3e-3; NoPE +0.07, post-norm +0.02, SiLU +0.01 |
| [a1-owt](a1-owt/README.md) | TinyStories recipe on OpenWebText | valid 3.946; 1.26 vs 0.47 bits/byte |
| [a1-weight-tying](a1-weight-tying/README.md) | Tied embedding and LM head on OWT | 3.871 vs 3.946 with 36% fewer params; best LR unchanged |
