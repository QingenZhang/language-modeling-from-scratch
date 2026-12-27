# A1 · Weight tying on OpenWebText

Component: [embeddings and weight tying](../../docs/notes/embedding.md) · Source: CS336 A1 §7.5,
own modification ([writeup](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#75-own-modification-weight-tying))

## Question

Does sharing the token embedding and LM head matrix help the OWT model, and does it move the best LR?

## Setup

| | |
| --- | --- |
| Independent variable | `--tie-weights` on/off; then peak LR 1e-3, 2e-3, 3e-3, 5e-3 for the tied model |
| Held fixed | the [OWT baseline](../a1-owt/README.md): 10,000 steps × B128, lr 3e-3 → 3e-4, warmup 200; LR sweep with quarter runs (2,500 steps, cosine to lr/10) |
| Params | 45.2M untied vs 28.8M tied (−V·d = −16.4M) |
| Init | shared matrix uses the LM head's small init (std ≈ 0.008), not the embedding's std 1 |
| Metric | final validation loss |
| Seeds | 1 |
| Hardware | RTX 3090 24 GB, WSL2, `--compile --bf16` |
| Code | `--tie-weights` in [`cs336_basics/model.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py) at A1 commit `b97bf01` |

## Results

All runs in [`results/summary.csv`](results/summary.csv).

![Weight tying](results/owt_tied.png)

| | Untied | Tied |
| --- | --- | --- |
| Parameters | 45.2M | 28.8M |
| Final valid loss | 3.946 | **3.871** |
| Wall time | 45.9 min | 44.7 min |

The tied curve is below the untied one at every evaluation: 0.09 lower at step 1,000 and 0.075–0.09
after that.

![Tied LR sweep](results/owt_tied_lr_sweep.png)

| Peak LR (tied, quarter) | 1e-3 | 2e-3 | 3e-3 | 5e-3 |
| --- | --- | --- | --- | --- |
| Final valid loss | 4.291 | **4.189** | **4.191** | 4.248 |

**Init matters.** Sharing the matrix at the embedding's std 1 makes the model copy its input at init:
the residual stream is close to the input embedding, so the input token's logit is ~‖e‖² ≈ d. Initial
loss was 16.6 instead of ln 32,000 ≈ 10.4, even with logits scaled by 1/√d. With the head's small init
it starts at 10.38, the same as untied.

## Conclusion

Tying gives −0.075 nats with 36% fewer parameters and does not move the best LR (flat 2e-3 to 3e-3), so
the full tied run at 3e-3 is already tuned. A plausible mechanism: with tying, every row of the
shared matrix gets the LM head's softmax gradient at every step, so the many rare OWT tokens learn
their input embeddings faster in this undertrained run. Limits: one seed, and the mechanism is not
isolated. Quarter-run losses compare only with each other, not with points on a full-run curve,
because the quarter schedule has fully decayed by step 2,500.
