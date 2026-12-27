# A1 · TinyStories recipe on OpenWebText

Component: [decoder-only transformer](../../docs/notes/transformer.md) · Source: CS336 A1 §7.4
`main_experiment` ([writeup](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#74-openwebtext-main_experiment))

## Question

What does the tuned TinyStories recipe reach on OpenWebText with the same model body and compute, and
how should the two losses be compared?

## Setup

| | |
| --- | --- |
| Independent variable | dataset and tokenizer: TinyStories + 10K BPE vs OWT + 32K BPE |
| Held fixed | 4 layers, d_model 512, 16 heads, d_ff 1344, ctx 256, untied head; 10,000 steps × B128 = 328M tokens; lr 3e-3 → 3e-4, warmup 200 (not retuned for OWT) |
| Params | 22.7M (TS) vs 45.2M (OWT); the extra 22.5M are all embedding and LM head, ~12.5M non-embedding in both |
| Metric | final validation loss; bits per byte |
| Seeds | 1 |
| Hardware | RTX 3090 24 GB, WSL2, `--compile --bf16`; OWT run 46 min, ~0.25 s/step |

## Results

[`results/summary.csv`](results/summary.csv)

![OWT vs TinyStories](results/owt_vs_ts.png)

| Dataset | Final valid loss | Perplexity | Bytes/token | Bits/byte |
| --- | --- | --- | --- | --- |
| TinyStories | 1.335 | 3.8 | 4.14 | 0.47 |
| OpenWebText | 3.946 | ~52 | 4.51 | 1.26 |

Bits per byte = loss / ln 2 / (bytes per token), using the compression measured in A1 §2.7. Train and
valid loss track each other (no overfitting), and OWT valid loss was still falling ~0.02 per 500 steps
at the end. Samples are locally fluent news prose that loses coherence after a sentence or two and
gets facts wrong.

## Conclusion

Per-token losses across tokenizers are not comparable; per byte, OWT is still ~2.7× harder for this
model. The gap is mostly the data (open-domain text, unpredictable names and facts), compounded by a
small non-embedding body, an undertrained run and hyperparameters carried over from TinyStories.
Next: [weight tying](../a1-weight-tying/README.md) on the same setup.
