# A1 · Batch size at a fixed token budget

Component: [batch size and gradient accumulation](../../docs/notes/grad-accum.md) · Source: CS336 A1
§7.2.2 `batch_size_experiment` ([writeup](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#722-batch-size-batch_size_experiment))

## Question

At a fixed number of training tokens, how does batch size change the final loss and the wall-clock
time, and what is the largest batch that fits on a 24 GB GPU?

## Setup

| | |
| --- | --- |
| Independent variable | batch size 1, 8, 32, 64, 128, 256 (384 and 512 tried) |
| Held fixed | TinyStories baseline model; 82M tokens (steps = 320,000 / B); peak LR rescaled by the square-root rule, lr = 3e-3 · √(B/128); warmup fixed in tokens (25,600 / B steps); cosine to lr/10 |
| Exception | B=1 got a short run: 20,000 steps = 5.1M tokens, lr 2.65e-4, warmup 2,000 |
| Metric | final validation loss; wall time |
| Seeds | 1 |
| Hardware | RTX 3090 24 GB, WSL2, `--compile --bf16` |
| Code | [`cs336_basics/train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) at A1 commit `b97bf01` |

## Results

All runs in [`results/summary.csv`](results/summary.csv).

![Batch sweep](results/batch_sweep.png)

| Batch | 1 (short) | 8 | 32 | 64 | 128 | 256 | 384 / 512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Peak LR | 2.65e-4 | 7.5e-4 | 1.5e-3 | 2.1e-3 | 3e-3 | 4.2e-3 | — |
| Tokens | 5.1M | 82M | 82M | 82M | 82M | 82M | — |
| Final valid loss | 2.60 | 1.597 | 1.542 | 1.515 | **1.508** | 1.518 | did not fit |
| Wall time | 5.7 min | 14.1 min | 8.4 min | 7.6 min | 6.3 min | 6.4 min | — |

- **Throughput.** B=1 runs at 0.017 s/step and B=8 at 0.021 s/step, so small-batch steps are almost all
  fixed overhead (~15K tokens/s at B=1 versus ~220K at B=128). Wall time stops falling at B=128: the GPU
  is saturated.
- **Loss per token.** Larger batches did better up to B=128, with B=256 about equal. I expected small
  batches to win per token; under the square-root LR rule they did not.
- **Memory.** B=256 is the largest batch that fits. At B=512 the GPU sits at 24.1 of 24.5 GB, WSL spills
  into shared system memory, and the run stalls with no out-of-memory error.

## Conclusion

B=128 is the sweet spot on this GPU: it saturates the hardware and gives the best loss for the token
budget. Limits: one seed, and the LR was rescaled by rule rather than tuned per batch size, which may
favour large batches. Gradient accumulation (larger effective batches without the memory) is not built
yet.
