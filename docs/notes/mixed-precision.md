# Mixed precision

[Study §2.4](../study-plan.md#24-mixed-precision) · [Build §2.4](../build-plan.md#24-mixed-precision) ·
Code (CS336 A1): `--bf16`, `--compile` in [`train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) ·
Experiment: [a1-lr-sweep, bf16 edge](../../experiments/a1-lr-sweep/README.md)

## Results

- **Speed.** TF32 matmuls ran the TinyStories baseline at 0.36 s/step: ~3.6 TFLOP per step is about
  10 TFLOPS, ~28% of the RTX 3090's dense TF32 peak. bf16 autocast plus `torch.compile` brought it to
  0.148 s/step (2.4×). A full run dropped from ~1 hour to ~25 minutes.
- **Same loss at a safe LR.** At lr 3e-3, bf16 runs match TF32 (quarter run 1.508 vs 1.507).
- **Lower stability edge.** At lr 3e-2, bf16 blew up early and ended at 2.166, versus 1.896 in TF32.

## What the implementation taught me

- Under bf16 autocast the hand-written cross-entropy returned bf16, so logits need `.float()` before
  the loss.
- `torch.compile` traced the whole A1 model and loss as one graph, with no breaks.
- Picking the LR a margin below the edge matters more under bf16, since precision moves the edge down.
