# Positional encoding

[Study §0.3](../study-plan.md#03-positional-encoding) · [Build §0.3](../build-plan.md#03-positional-encoding) ·
Code (CS336 A1): `--no-rope` in [`TransformerLM`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L250); RoPE in [rope](rope.md) ·
Experiment: [a1-ablations, NoPE](../../experiments/a1-ablations/README.md)

## Problem

Self-attention is permutation-equivariant: without position information, a token sees a bag of
earlier tokens. Under a causal mask the model can still infer position, for example from how many
tokens it can attend to, but it has to learn that.

## Isolating experiment

RoPE versus no position embedding (NoPE), quarter run on TinyStories: **1.508 vs 1.578**. That is the
largest gap among the ablations that train stably. The gap is widest early (2.34 vs 2.64 at step 250)
and narrows as NoPE learns position from data. One seed. Samples from both models are fluent at this
loss.

## Still to build

Sinusoidal and learned absolute positions (build order step 10) have not been built or compared.
