# Decoder-only transformer

[Study §1.7](../study-plan.md#17-decoder-only-transformer) · [Build §1.7](../build-plan.md#17-decoder-only-transformer) ·
Code (CS336 A1): [`TransformerLM`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L250), [`MultiHeadSelfAttention`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L142) ·
Tests: A1 `test_transformer_lm` · Experiments: [a1-owt](../../experiments/a1-owt/README.md) ·
Writeup: [A1 §3.5](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#35-resource-accounting-transformer_accounting)

## Parameter count

Untied embedding and head, RMSNorm gains, no biases:

P = 2VD + L(4D² + 3DF + 2D) + D

Per layer: 4D² for Q, K, V and the output projection, 3DF for SwiGLU, and 2D for two norm gains.

| Model | V | L | D | F | P |
| --- | --- | --- | --- | --- | --- |
| TinyStories baseline | 10K | 4 | 512 | 1344 | 22.7M |
| OWT baseline | 32K | 4 | 512 | 1344 | 45.2M (28.8M tied) |
| GPT-2 XL shape | 50,257 | 48 | 1600 | 4288 | 1.64B |

Both small models have ~12.5M non-embedding parameters; the vocabulary sets the rest.

## Where the FLOPs go

At T = 1,024 the FFN is 57.5% of GPT-2 XL's 3.52 forward TFLOPs, the projections 28.7%, QKᵀ and the
weighted values 9.2%, and the LM head 4.7%. At T = 16,384 attention's T² terms rise to 61.7%. For
GPT-2 small, the LM head is still 27%.

## Trained models

| Data | Steps × batch × ctx | Final valid loss |
| --- | --- | --- |
| TinyStories | 10,000 × 128 × 256 | 1.335 (lr 3e-3; target ≤ 1.45) |
| OpenWebText | 10,000 × 128 × 256 | 3.946 untied, 3.871 tied |

A temperature-0.8, top-p 0.9 TinyStories sample is a coherent short story. OWT samples are fluent
for a sentence or two, then repeat and contradict themselves.
