# Batch size and gradient accumulation

[Study §2.3](../study-plan.md#23-batch-size-and-gradient-accumulation) · [Build §2.3](../build-plan.md#23-batch-size-and-gradient-accumulation) ·
Code (CS336 A1): [`get_batch`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/data.py#L8), [`train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) ·
Experiment: [a1-batch-size](../../experiments/a1-batch-size/README.md)

## Isolating experiment

Batch 8 to 256 at a fixed 82M tokens, LR scaled by √(B/128): B=128 gives the best loss (1.508) and is
where wall time stops falling (6.3 min, versus 14.1 min at B=8). B=256 ties on loss. Small batches are
overhead-bound: B=1 and B=8 take nearly the same time per step (0.017 vs 0.021 s). B=384 and B=512
don't fit in 24 GB. WSL spills into shared memory and stalls with no out-of-memory error.

## Still to build

Gradient accumulation, to reach larger effective batches than fit in memory.
