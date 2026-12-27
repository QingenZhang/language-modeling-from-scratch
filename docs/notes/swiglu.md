# SwiGLU

[Study §1.4](../study-plan.md#14-swiglu) · [Build §1.4](../build-plan.md#14-swiglu) ·
Code (CS336 A1): [`SwiGLU`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L72), [`SiLUFFN`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L191) · Tests: A1 `test_swiglu` ·
Experiment: [a1-ablations, SiLU](../../experiments/a1-ablations/README.md)

## Property

SwiGLU computes W2(SiLU(W1x) ⊙ W3x): a third matrix gates the hidden units elementwise. With three
matrices instead of two, d_ff ≈ 8/3·d keeps the parameter count of a 4·d ungated FFN. Here d_ff = 1344
at d = 512.

## Isolating experiment

Ungated W2·SiLU(W1x) with d_ff = 2048 (22.83M parameters versus 22.70M), quarter run on TinyStories:
**1.519 vs 1.508**. SwiGLU is at or below SiLU for the whole run, which matches Shazeer (2020), but
0.011 with one seed is not separated from noise.
