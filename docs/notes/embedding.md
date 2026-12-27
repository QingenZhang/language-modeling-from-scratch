# Embeddings and weight tying

[Study §0.2](../study-plan.md#02-embeddings-and-weight-tying) · [Build §0.2](../build-plan.md#02-embeddings-and-weight-tying) ·
Code (CS336 A1): [`Embedding`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L28), [`Linear`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L9), `--tie-weights` in
[`TransformerLM`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L250) · Experiment: [weight tying](../../experiments/a1-weight-tying/README.md)

## Problem

The token embedding (V × d) and the LM head (d × V) are the two largest matrices in a small model with
a big vocabulary. For the 32K OWT model they are 2 × 16.4M of 45.2M parameters. Weight tying uses one
matrix for both (Vaswani et al. 2017, §3.4).

## Property

- Tying removes V·d parameters: 45.2M → 28.8M for the OWT model.
- With tying, each row gets gradient from the input side only when its token appears, and from the
  output side at every step through the softmax.
- Init scales conflict. The embedding wants std ~1, the head a small std. A shared std-1 matrix makes
  the model predict its own input at init (logit of the input token ≈ ‖e‖² ≈ d).

## Isolating experiment

[a1-weight-tying](../../experiments/a1-weight-tying/README.md): same OWT run with and without tying.
Tied valid loss 3.871 versus 3.946 untied (−0.075) with 36% fewer parameters, ahead at every
evaluation. A tied-model LR sweep gives the same optimum (2e-3 to 3e-3).

## What the implementation taught me

Initial loss is a cheap check. The first tied run started at 16.6, not ln 32,000 ≈ 10.4, even with
logits scaled by 1/√d. Initializing the shared matrix with the head's small std (≈ 0.008) fixed it
(10.38).
