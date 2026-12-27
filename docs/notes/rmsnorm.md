# RMSNorm

[Study §1.2](../study-plan.md#12-rmsnorm) · [Build §1.2](../build-plan.md#12-rmsnorm) ·
Code (CS336 A1): [`RMSNorm`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L46), `--norm none` · Tests: A1 `test_rmsnorm` ·
Experiment: [a1-ablations, no norm](../../experiments/a1-ablations/README.md)

## Problem

In a residual network the stream's scale grows with depth and training. Sublayers and the LM head see
inputs whose scale drifts, so activations and gradients can blow up at a high learning rate.

## Property

RMSNorm divides by the root mean square, x / √(mean(x²) + ε), then applies a learned gain. Unlike
LayerNorm it does not subtract the mean and has no bias, which saves one reduction. It fixes the scale
of each sublayer's input and of the final logits.

## Isolating experiment

Removing every RMSNorm (TinyStories, quarter run):

| LR | No norm | With RMSNorm |
| --- | --- | --- |
| 3e-3 | NaN by step 250, also in TF32 | 1.508 |
| 1e-3 | 1.616, one loss spike of ~7,100 at step 1200 | |
| 3e-4 | 1.871 | |

The norm is what makes the tuned LR usable. Without it the model needs a lower LR to survive and then
learns more slowly. Initial loss without the final norm is 17.4 instead of ~9.3 (≈ ln 10,000).

## Still to build

LayerNorm and the RMSNorm-versus-LayerNorm comparison [E2](../../experiments/README.md#index). The A1
ablation removes the norm, which is a different question.
