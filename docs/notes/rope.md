# Rotary positional embeddings

[Study §1.3](../study-plan.md#13-rotary-positional-embeddings) · [Build §1.3](../build-plan.md#13-rotary-positional-embeddings) ·
Code (CS336 A1): [`RotaryPositionalEmbedding`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L93) · Tests: A1 `test_rope` ·
Experiment: [a1-ablations, NoPE](../../experiments/a1-ablations/README.md)

## Problem

Absolute position embeddings are added to the token embedding, so position and content mix in the
residual stream, and positions beyond the training length are unseen. RoPE instead rotates each
query and key pair of dimensions by an angle proportional to position.

## Property

The rotation is orthogonal, so it keeps norms. The score q_mᵀk_n depends only on the offset m − n,
which makes attention relative-position aware with no parameters. Each pair i rotates at frequency
θ^(−2i/d) (θ = 10,000 here), from fast to slow.

## Isolating experiment

Removing RoPE (NoPE) costs 0.07 nats at a quarter budget on TinyStories (1.508 → 1.578), most of it
early in training. See [positional encoding](positional.md).
