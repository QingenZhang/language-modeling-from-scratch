# Residual connections and pre-norm

[Study §1.1](../study-plan.md#11-residual-connections-and-pre-norm) · [Build §1.1](../build-plan.md#11-residual-connections-and-pre-norm) ·
Code (CS336 A1): [`TransformerBlock`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L206), `--norm pre|post` ·
Experiment: [a1-ablations, post-norm](../../experiments/a1-ablations/README.md)

## Problem

The original Transformer normalizes after each residual add (post-norm), x ← Norm(x + f(x)). Deep
post-norm models need careful warmup to train at all.

## Property

Pre-norm, x ← x + f(Norm(x)), leaves an identity path from the embedding to the final norm, so the
gradient reaches early layers unchanged. Post-norm puts a norm on that path at every layer, which
rescales the gradient each time.

## Isolating experiment

Post-norm versus pre-norm, 4 layers, quarter run on TinyStories: **1.531 vs 1.508**. Post-norm is stable
at this depth and LR but behind from step 500 on. One seed, so the 0.02 gap is small evidence. The
difference is expected to grow with depth, which this run doesn't test.
