# A1 · Architecture ablations: norm, norm placement, position, gating

Components: [RMSNorm](../../docs/notes/rmsnorm.md) · [pre-norm](../../docs/notes/pre-norm.md) ·
[positional encoding](../../docs/notes/positional.md) · [SwiGLU](../../docs/notes/swiglu.md) · Source: CS336
A1 §7.3 ([writeup](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/writeup.md#73-ablations-and-architecture-modifications))

## Question

How much does each part of the LLaMA-style block buy on TinyStories: RMSNorm, its pre-norm
placement, RoPE, and the SwiGLU gate?

## Setup

| | |
| --- | --- |
| Arms | baseline (pre-norm RMSNorm, RoPE, SwiGLU d_ff 1344); no norm (`--norm none`) at lr 3e-3, 1e-3, 3e-4; post-norm (`--norm post`); NoPE (`--no-rope`); ungated SiLU FFN (`--ffn silu --d-ff 2048`, 22.83M vs 22.70M params) |
| Held fixed | quarter run (2,500 steps × B128 = 82M tokens), lr 3e-3 (except the no-norm LR arms), warmup 200, cosine to lr/10 |
| Metric | final validation loss; stability |
| Seeds | 1 |
| Hardware | RTX 3090 24 GB, WSL2, `--compile --bf16` (one no-norm run repeated in TF32) |
| Code | [`cs336_basics/model.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py) at A1 commit `b97bf01` |

## Results

All runs in [`results/summary.csv`](results/summary.csv). Baseline `wu200_q_bf16`: **1.508**.

| Arm | Final valid loss | Δ vs baseline |
| --- | --- | --- |
| No norm, lr 3e-3 | NaN by step 250 (also in TF32) | diverged |
| No norm, lr 1e-3 | 1.616 | +0.108 |
| No norm, lr 3e-4 | 1.871 | +0.363 |
| Post-norm | 1.531 | +0.023 |
| NoPE | 1.578 | +0.070 |
| SiLU, matched params | 1.519 | +0.011 |

**No norm.** At lr 3e-3 the run diverges right after warmup peaks at step 200. The TF32 rerun blows up at
the same point (valid ~1.6e9), so the missing norm is the cause, not bf16. Lowering the LR restores
training at a cost, and even lr 1e-3 had one training step with loss ~7,100 at step 1200 before
recovering. Initial loss is 17.4 instead of ~9.3, because the residual stream's scale goes straight into
the logits.

![No norm](results/layer_norm_ablation.png)

**Post-norm** trains stably at 4 layers but is behind from step 500 on.

![Post-norm](results/pre_norm_ablation.png)

**NoPE** is the largest gap among stable arms. It is widest early (2.64 vs 2.34 at step 250) and
narrows: a causal model can learn position, but RoPE gives it for free.

![NoPE](results/no_pos_emb.png)

**SiLU vs SwiGLU** at matched parameters: SwiGLU is at or below SiLU for the whole run.

![SiLU](results/swiglu_ablation.png)

## Conclusion

Ranking by cost of removal: the norm (it is what makes a high LR possible) ≫ RoPE > pre-norm placement >
the SwiGLU gate. Limits: one seed and a quarter budget, so the SwiGLU and post-norm gaps (0.01–0.02)
are not separated from seed noise. This removes the norm; replacing RMSNorm with LayerNorm is
[E2](../README.md#index), still planned.
