# A1 · Learning rate, warmup and the edge of stability

Components: [LR schedules and warmup](../../docs/notes/lr-schedule.md) ·
[mixed precision](../../docs/notes/mixed-precision.md) · Source: CS336 A1 §7.2.1
`learning_rate` ([writeup](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#721-learning-rate-learning_rate))

## Question

What peak learning rate trains the TinyStories baseline best, and how far is it from the point
where training becomes unstable?

## Setup

| | |
| --- | --- |
| Independent variable | peak LR on a ~3× log grid, 3e-4 to 3e-1; then warmup 200 vs 1000; then TF32 vs bf16 at 3e-2 |
| Held fixed | 22.7M-param model (4 layers, d_model 512, 16 heads, d_ff 1344, ctx 256, vocab 10K, RoPE, untied head); AdamW β (0.9, 0.95), wd 0.1, clip 1.0; cosine to lr/10; batch 128 |
| Budget | quarter runs: 2,500 steps = 82M tokens; best two LRs confirmed with full 10,000-step runs (328M tokens) |
| Metric | final validation loss (20 batches of TinyStories valid) |
| Seeds | 1 (seed 0) |
| Hardware | RTX 3090 24 GB, WSL2. Sweep in TF32 (~17 min/run); warmup and full runs with `--compile --bf16` |
| Code | [`cs336_basics/train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) at A1 commit `b97bf01` |

Command (quarter run, bf16; run from the A1 repo):

```sh
uv run python -m cs336_basics.train --train data/ts_train.npy --valid data/ts_valid.npy \
  --out checkpoints/wu200_q_bf16.pt --batch-size 128 --max-iters 2500 \
  --lr-max 3e-3 --lr-min 3e-4 --warmup-iters 200 --compile --bf16
```

## Results

All runs in [`results/summary.csv`](results/summary.csv).

![LR sweep](results/lr_sweep.png)

| Peak LR | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 | 1e-1 | 3e-1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Final valid loss (quarter, TF32) | 1.882 | 1.596 | **1.507** | 1.578 | 1.896 | 2.862 | 3.611 |
| Behaviour | slow | | best | | early spikes | rises mid-run | diverges |

- **Full runs.** lr 3e-3 → **1.3348**, lr 5e-3 → **1.3333** (target ≤ 1.45). The first baseline at lr 1e-3
  reached 1.3897, so tuning the LR alone gained ~0.055 nats. ![Full runs](results/full_bf16.png)
- **Warmup.** 200 vs 1000 steps at 3e-3: 1.508 vs 1.515, so 200 was kept.
  ![Warmup](results/warmup.png)
- **Precision moves the edge.** At lr 3e-2, bf16 + compile blew up early (loss > 5 until ~step 1300) and
  ended at 2.166, versus 1.896 in TF32. ![bf16 edge](results/edge_bf16.png)
- Gradient clipping kept even lr 3e-1 finite: validation loss climbed from 5.1 to 6.3, but never NaN.

## Conclusion

The best LR (3e-3, flat to 5e-3) sits about one decade below the edge of stability (3e-2), and one
3× step below the edge is already worse. "Pick the largest LR that stays clear of the spikes" holds,
with a margin, because lower precision moves the edge down. Limits: one seed, and β, ε and weight decay
were not swept. This sweep tunes the **peak LR** under one schedule; comparing schedule shapes is
[E3](../README.md#index), still planned.
