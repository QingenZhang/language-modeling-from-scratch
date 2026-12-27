# Learning-rate schedules and warmup

[Study §2.2](../study-plan.md#22-learning-rate-schedules-and-warmup) · [Build §2.2](../build-plan.md#22-learning-rate-schedules-and-warmup) ·
Code (CS336 A1): [`get_lr_cosine_schedule`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/training.py#L97), [`AdamW`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/training.py#L50), [`clip_gradients`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/training.py#L113) ·
Experiment: [a1-lr-sweep](../../experiments/a1-lr-sweep/README.md)

## Property

Linear warmup to lr_max, then cosine decay to lr_min = lr_max/10 at the last step. The peak LR sets the
size of the early updates, and the decay lets the model settle late in the run.

## Isolating experiment

Peak-LR sweep, TinyStories quarter runs: best **3e-3** (1.507), flat to 5e-3 in full runs (1.3348 vs
1.3333). Instability starts at 3e-2 (early spikes), 1e-1 rises mid-run, and 3e-1 diverges. Gradient
clipping at norm 1.0 kept even 3e-1 finite. Warmup 200 versus 1000 made no difference (1.508 vs
1.515). The same optimum held on OWT with tied weights (2e-3 to 3e-3).

## What the implementation taught me

- The best LR sits about a decade below the edge of stability, not at it.
- Shortening the schedule to a quarter run decays the LR fully by step 2,500, so quarter-run losses
  compare only with each other, not with the same step of a full run.

## Still to build

Comparing schedule shapes (constant, cosine, warmup-stable-decay) is
[E3](../../experiments/README.md#index), still planned.
