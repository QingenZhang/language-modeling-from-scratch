# Build plan · Month 2, weeks 0–3

What to **implement and measure**. Its companion, the [study plan](study-plan.md), says
what to understand. Both use the same numbered headings, so each section here has a
partner with the same anchor in the study plan. The
[component map](../README.md#component-map) tracks status, and the
[build order](#build-order) says what to build next.

## Build order

The CS336 assignment handouts set the **order** and the **spec**: build each A1 problem
in handout order and make its test in the A1 suite pass (see
[using the assignments](cs336/README.md#using-the-assignments-here)). This plan sits on
top of them. Each numbered section below adds this repository's own tests, notes and
experiments, and some sections are **add-ons** that the assignments don't ask for. An
add-on is built right after the A1 problem it depends on. Section numbers are topic ids
shared with the study plan. They are not the build order, so follow this table instead.

The week labels are targets. If A1 takes longer, stretch the calendar rather than drop
the experiments, because the experiments and the report are what the assignments don't
cover.

| Step | Source | Build | Plan section |
| --- | --- | --- | --- |
| 1 | A1 §2 | `unicode1`, `unicode2`, `train_bpe`, `tokenizer`, `tokenizer_experiments` | [0.1](#01-byte-pair-encoding) |
| 2 | A1 §3.3 | `linear`, `embedding` | [0.2](#02-embeddings-and-weight-tying) (weight tying comes in step 11) |
| 3 | A1 §3.4.1 | `rmsnorm` | [1.2](#12-rmsnorm) |
| 4 | Add-on | `LayerNorm` and `make_norm(kind)`, needed for E2 | [1.2](#12-rmsnorm) |
| 5 | A1 §3.4.2 | `positionwise_feedforward` (SwiGLU) | [1.4](#14-swiglu) |
| 6 | A1 §3.4.3 | `rope` | [1.3](#13-rotary-positional-embeddings) |
| 7 | A1 §3.4.4 | `softmax`, `scaled_dot_product_attention` | [0.4](#04-scaled-dot-product-attention) |
| 8 | Add-on | `attention_backward` (derivation D1) and experiment E1 | [0.4](#04-scaled-dot-product-attention), [E1](#experiments) |
| 9 | A1 §3.4.5 | `multihead_self_attention` with causal mask and RoPE | [0.5](#05-multi-head-attention), [0.6](#06-causal-masking) |
| 10 | Add-on | Sinusoidal and learned absolute positions; GQA (`n_kv_heads`) | [0.3](#03-positional-encoding), [1.5](#15-grouped-query-attention) |
| 11 | A1 §3.4–3.5 | `transformer_block`, `transformer_lm`, `transformer_accounting` | [1.1](#11-residual-connections-and-pre-norm), [1.7](#17-decoder-only-transformer) |
| 12 | Add-on | Weight tying; `ModelConfig` switches; `count_params` | [0.2](#02-embeddings-and-weight-tying), [1.7](#17-decoder-only-transformer) |
| 13 | A1 §4.1–4.3 | `cross_entropy`, `learning_rate_tuning`, `adamw`, `adamw_accounting` | [2.1](#21-training-loop-and-data-pipeline), [3.3](#33-memory-budget) |
| 14 | A1 §4.4–4.5 | `learning_rate_schedule`, `gradient_clipping` | [2.2](#22-learning-rate-schedules-and-warmup), [2.5](#25-gradient-clipping-and-instability) |
| 15 | A1 §5 | `data_loading`, `checkpointing`, `training_together` | [2.1](#21-training-loop-and-data-pipeline) |
| 16 | A1 §6 | `decoding` (uncached) | [1.6](#16-kv-caching) |
| 17 | Add-on | KV cache, checked against step 16 | [1.6](#16-kv-caching) |
| 18 | A1 §7.1–7.2 | `experiment_log`, `learning_rate`, `batch_size_experiment`, `generate` | [2.2](#22-learning-rate-schedules-and-warmup), [2.3](#23-batch-size-and-gradient-accumulation), [M3](#m3-trained-model-end-of-week-2) |
| 19 | A1 §7.3 | `layer_norm_ablation`, `pre_norm_ablation`, `no_pos_emb`, `swiglu_ablation` | [1.1](#11-residual-connections-and-pre-norm)–[1.4](#14-swiglu) |
| 20 | Add-on | E2 (RMSNorm versus LayerNorm), E3 (schedules), E4 (width versus depth), optional E8 | [Experiments](#experiments) |
| 21 | A1 §7.4–7.5 | `main_experiment` on OpenWebText | [M5](#m5-graduation) |
| 22 | A2 | Profiling, mixed precision, memory profiling | [3.2](#32-profiling), [2.4](#24-mixed-precision), [3.3](#33-memory-budget) |
| 23 | Add-on | E5 (KV-cache speed), E6 (predicted versus measured memory) | [Experiments](#experiments), [3.7](#37-inference-batching-and-kv-cache-memory) |
| 24 | A2 | Attention baseline, `torch.compile`, FlashAttention-2 in Triton (NVIDIA GPU) | [3.6](#36-memory-efficient-attention) |
| 25 | A2 | Communication, DDP variants, `communication_accounting`, optimizer sharding | [3.4](#34-data-parallelism-and-all-reduce), [3.5](#35-tensor-and-pipeline-parallelism), [3.3](#33-memory-budget) |
| 26 | Add-on | E7 (1 versus 2 processes on `gloo`) and the report | [E7](#experiments), [M5](#m5-graduation) |

Sections 2.6, 2.7 and 3.1 are reading and accounting that run alongside these steps.
A3, A4 and A5 follow [after Month 2](#after-month-2).

## Ground rules

- **Test first.** For each component, write a small deterministic test from a hand-worked
  example, then implement. Reference implementations (`torch.nn.functional`,
  `tiktoken` and so on) may appear only inside tests, as oracles.
- **From scratch means** PyTorch tensors, `nn.Parameter` and autograd. Do not use
  `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `F.scaled_dot_product_attention` or
  `torch.optim` in `src/`; build those yourself.
- **CPU-testable.** Every test runs on a laptop CPU in seconds. GPU-only checks are
  marked `@pytest.mark.gpu` and skipped without CUDA.
- **One file per component**, named by its slug where possible. The module docstring
  links to its note and tests.
- **Experiments are reproducible from a config file.** Training runs read a TOML file
  under `experiments/`; raw runs and checkpoints stay in the ignored `runs/` folder.

### Hardware

Tests and the week 0–1 work need only a CPU. A 10–30M-parameter model trained for a few
hundred million tokens wants a single GPU, such as a cloud notebook or a rented card.
Apple-silicon `mps` also works for slower runs. The two-process distributed run in
week 3 can use the `gloo` backend on CPU, so it does not need two GPUs. Record the
hardware in every experiment.

## Module map

| Area | Files (under `src/lm_scratch/`) | Tests (under `tests/`) |
| --- | --- | --- |
| Baselines | `baselines/bigram.py` ✅ | `baselines/test_bigram.py` ✅ |
| Tokenizer | `tokenizer/bpe.py` | `tokenizer/test_bpe.py` |
| Model | `model/layers.py` (Linear, Embedding), `model/positional.py`, `model/attention.py`, `model/norm.py`, `model/rope.py`, `model/ffn.py`, `model/kv_cache.py`, `model/transformer.py` | one `model/test_<file>.py` per file |
| Training | `training/data.py`, `training/loss.py`, `training/optim.py`, `training/schedule.py`, `training/train.py`, `training/generate.py` | `training/test_<file>.py` |
| Systems | `systems/accounting.py`, `systems/profile.py`, `systems/ddp.py`, `systems/bench_inference.py` | `systems/test_<file>.py` |

---

## Week 0 · Representation and attention

### 0.1 Byte-pair encoding

**CS336:** [L01](cs336/lectures.md#l01-overview-tokenization) · A1 §2 `unicode1`, `unicode2`, `train_bpe`, `tokenizer`, `tokenizer_experiments` ([course map](cs336/README.md#plan-section--course-material))

Files: `tokenizer/bpe.py` · `tests/tokenizer/test_bpe.py` · slug `bpe`

- `train_bpe(text, vocab_size, special_tokens) -> (vocab, merges)`: byte-level, with
  regex pre-tokenization (the GPT-2 pattern) so that merges never cross a pre-token.
- `Tokenizer.encode` / `decode` / `save` / `load`.
- Tests, in this order: the `aaaaa` pair-count exercise from the study plan; tie-breaking
  between equal counts; merges never crossing document boundaries or special tokens;
  round-trip of multilingual text, emoji, whitespace runs and special tokens.
- **Done when** it trains a 10k vocabulary on a 10 MB TinyStories sample and reports
  bytes per token and encode throughput (write both into `notes/bpe.md`).

### 0.2 Embeddings and weight tying

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (parameter counting), [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.3 `linear`, `embedding`. A1 uses an untied LM head; tying is this repo's addition ([course map](cs336/README.md#plan-section--course-material))

Files: `model/layers.py` · slug `embedding`

- `Linear` and `Embedding` as `nn.Module`s with explicit `nn.Parameter`s and
  truncated-normal initialization.
- Tests: shapes; equality with a one-hot matrix product; with tying on, one shared
  tensor and gradient flowing into it from both ends.

### 0.3 Positional encoding

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §7.3 `no_pos_emb` (ablation) ([course map](cs336/README.md#plan-section--course-material))

Files: `model/positional.py` · slug `positional`

- Sinusoidal and learned absolute positional embeddings, used until RoPE lands in 1.3
  and kept for comparison afterwards.
- Test: attention without positions is permutation-equivariant, and with positions it
  is not.

### 0.4 Scaled dot-product attention

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.4 `softmax`, `scaled_dot_product_attention` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/attention.py` · slug `attention`

- `softmax(x, dim)` (stable) and `scaled_dot_product_attention(q, k, v, mask)`.
- `attention_backward(q, k, v, d_out)`: your derivation D1 written as code.
- Tests: forward equals `F.scaled_dot_product_attention`; `attention_backward` equals
  autograd; softmax stays finite on logits of ±1e4.
- **Experiment E1** (below) closes the week.

### 0.5 Multi-head attention

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.5 `multihead_self_attention` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/attention.py` · slug `multi-head-attention`

- `MultiHeadSelfAttention(d_model, n_heads)` with one fused QKV projection, using
  `einops` or explicit reshapes.
- Test: matches a per-head loop implementation.

### 0.6 Causal masking

**CS336:** A1 §3.4.5 `multihead_self_attention` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/attention.py` · slug `causal-mask`

- Test: changing tokens after position *t* leaves logits at positions ≤ *t* unchanged.

### M1 Representation (end of week 0)

BPE trains and round-trips; attention forward and backward match references; E1 is
written up; `notes/attention.md` holds derivation D1.

---

## Week 1 · Modern transformer architecture

### 1.1 Residual connections and pre-norm

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4 `transformer_block`; §7.3 `pre_norm_ablation` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/transformer.py` (`Block`) · slug `pre-norm`

- `Block` with `norm="pre" | "post"` so that ablations can switch it from config.

### 1.2 RMSNorm

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.1 `rmsnorm`; §7.3 `layer_norm_ablation` (removes the norm, unlike our E2) ([course map](cs336/README.md#plan-section--course-material))

Files: `model/norm.py` · slug `rmsnorm`

- `RMSNorm` and `LayerNorm`, both from scratch, behind one `make_norm(kind)` factory.
  E2 depends on that switch.
- Tests: match the formulas on a hand example; fp32 upcast inside when input is bf16.

### 1.3 Rotary positional embeddings

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.3 `rope` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/rope.py` · slug `rope`

- Precomputed cos/sin buffers; applied to *q* and *k* only.
- Tests: norm preserved; ⟨R_m q, R_n k⟩ unchanged when *m* and *n* shift by the same
  offset.

### 1.4 SwiGLU

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.2 `positionwise_feedforward`; §7.3 `swiglu_ablation` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/ffn.py` · slug `swiglu`

- `SwiGLU(d_model, d_ff)` and a `GeluMLP` for comparison; `d_ff` defaults to
  8/3 · d_model rounded to a multiple of 64.

### 1.5 Grouped-query attention

**CS336:** [L10](cs336/lectures.md#l10-inference) (shrinking the KV cache), [L04](cs336/lectures.md#l04-attention-alternatives-and-mixture-of-experts) · Not in A1 ([course map](cs336/README.md#plan-section--course-material))

Files: `model/attention.py` · slug `gqa`

- Add `n_kv_heads` to `MultiHeadSelfAttention`: `n_kv_heads = n_heads` is MHA, `1`
  is MQA.
- Test: GQA with `n_kv_heads = n_heads` equals MHA given the same weights.

### 1.6 KV caching

**CS336:** [L10](cs336/lectures.md#l10-inference) · Not in A1; A1 §6 `decoding` is the uncached baseline ([course map](cs336/README.md#plan-section--course-material))

Files: `model/kv_cache.py`, `training/generate.py` · slug `kv-cache`

- Preallocated cache per layer; `generate(model, prompt, max_new_tokens,
  temperature, top_p, use_cache)`.
- Test: cached and uncached generation produce identical logits at every step
  (`torch.allclose` in fp32).

### 1.7 Decoder-only transformer

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.1, §3.5 `transformer_lm`, `transformer_accounting` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/transformer.py` (`TransformerLM`, `ModelConfig`) · slug `transformer`

- Every architectural choice from 1.1–1.5 is a `ModelConfig` field, so an ablation is a
  one-line config change.
- `systems/accounting.py::count_params(config)` computes the count analytically. A test
  checks that it equals `sum(p.numel() for p in model.parameters())`.
- Reference configuration, about 14.5M parameters with a tied 10k vocabulary:
  `d_model=384, n_layers=6, n_heads=6, d_ff=1024, vocab=10000, context=256`.
  Per layer that is 4d² for attention, 3·d·d_ff for SwiGLU and 2d for the norms.

### M2 Architecture (end of week 1)

`TransformerLM` overfits a single batch to near-zero loss; the analytical parameter
count matches; KV-cache generation matches uncached; every week 0–1 note answers the
three questions.

---

## Week 2 · Training and scaling

### 2.1 Training loop and data pipeline

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 §4.1–4.3 `cross_entropy`, `adamw`; §5 `data_loading`, `checkpointing`, `training_together` ([course map](cs336/README.md#plan-section--course-material))

Files: `training/data.py`, `training/loss.py`, `training/optim.py`, `training/train.py`
· slug `training-loop`

- Tokenize the dataset once into a `uint16` `np.memmap`; sample random windows.
- Stable `cross_entropy(logits, targets)`; `AdamW` written from scratch.
- `python -m lm_scratch.training.train --config experiments/<id>/<run>.toml`.
  Logs train and validation loss, gradient norm, learning rate, tokens per second and
  peak memory to a JSONL file under `runs/`.
- Checkpointing that saves model, optimizer, schedule, RNG state and step.
- Tests: loss equals `F.cross_entropy`; one AdamW step equals `torch.optim.AdamW`;
  resume-from-checkpoint gives the same next update as an uninterrupted run.

### 2.2 Learning-rate schedules and warmup

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters), [L11](cs336/lectures.md#l11-scaling-laws-part-2) · A1 §4.4 `learning_rate_schedule`; §4.2 `learning_rate_tuning`; §7.2 `learning_rate` ([course map](cs336/README.md#plan-section--course-material))

Files: `training/schedule.py` · slug `lr-schedule` · used by **E3**

- Constant, linear warmup with cosine decay, and warmup-stable-decay, all as pure
  functions of the step.

### 2.3 Batch size and gradient accumulation

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 §7.2 `batch_size_experiment` ([course map](cs336/README.md#plan-section--course-material))

Files: `training/train.py` · slug `grad-accum`

- `micro_batch_size` and `grad_accum_steps` in config. Test: *k* accumulated
  micro-batches give the same gradient as one batch of *k*× size.

### 2.4 Mixed precision

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting), [L05](cs336/lectures.md#l05-gpus-tpus) · A2 `mixed_precision_accumulation`, `benchmarking_mixed_precision` ([course map](cs336/README.md#plan-section--course-material))

Files: `training/train.py` · slug `mixed-precision`

- `torch.autocast` with bf16; fp32 master weights and optimizer state. Record the
  speed and memory difference against fp32 in `notes/mixed-precision.md`.

### 2.5 Gradient clipping and instability

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) (stability tricks) · A1 §4.5 `gradient_clipping`; §7.2.3 debugging tips ([course map](cs336/README.md#plan-section--course-material))

Files: `training/optim.py` · slug `grad-clip`

- Global-norm clipping. Log the gradient norm before clipping and the fraction of steps
  that were clipped.

### 2.6 Data quality

**CS336:** [L13](cs336/lectures.md#l13-data-sources-datasets), [L14](cs336/lectures.md#l14-data-filtering-deduplication-mixing-synthetic-data) · A4 (after Month 2) ([course map](cs336/README.md#plan-section--course-material))

Slug `data-quality`. Optional experiment E8: train on a deduplicated subset and on an
unfiltered subset of the same token count.

### 2.7 Model size versus training tokens

**CS336:** [L09](cs336/lectures.md#l09-scaling-laws-part-1), [L11](cs336/lectures.md#l11-scaling-laws-part-2), [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (6ND) · A1 `transformer_accounting`, `adamw_accounting`; A3 (after Month 2) ([course map](cs336/README.md#plan-section--course-material))

Slug `scaling`. `systems/accounting.py::flops_per_token(config)` (≈ 6N plus attention)
sets equal-compute budgets for **E4**.

### M3 Trained model (end of week 2)

A 10–30M model trained on TinyStories with a clean loss curve and coherent samples. E2,
E3 and E4 are written up, each with at least two seeds per arm.

---

## Week 3 · Systems and inference

### 3.1 GPU memory hierarchy and arithmetic intensity

**CS336:** [L05](cs336/lectures.md#l05-gpus-tpus), [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (roofline), [L06](cs336/lectures.md#l06-kernels-triton) ([course map](cs336/README.md#plan-section--course-material))

Slug `arithmetic-intensity`. A short script that benchmarks a matmul and an elementwise
op across sizes and plots achieved FLOP/s against arithmetic intensity on a roofline.

### 3.2 Profiling

**CS336:** [L06](cs336/lectures.md#l06-kernels-triton) · A2 §1.1 `benchmarking_script`, `nsys_profile` ([course map](cs336/README.md#plan-section--course-material))

Files: `systems/profile.py` · slug `profiling`

- `python -m lm_scratch.systems.profile --config ...`: times forward, backward and
  optimizer step separately with warm-up and synchronization, and exports a
  `torch.profiler` trace. Report the top operations by time.

### 3.3 Memory budget

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 `adamw_accounting`; A2 `memory_profiling` ([course map](cs336/README.md#plan-section--course-material))

Files: `systems/accounting.py` · slug `memory-budget` · used by **E6**

- `memory_budget(config, batch, dtype)` returns parameters, gradients, optimizer state
  and estimated activations in bytes, **before** anything is allocated.

### 3.4 Data parallelism and all-reduce

**CS336:** [L07](cs336/lectures.md#l07-parallelism-part-1) · A2 §2 `distributed_communication_single_node`, `naive_ddp`, `ddp_overlap_*` ([course map](cs336/README.md#plan-section--course-material))

Files: `systems/ddp.py` · slug `ddp` · used by **E7**

- Your own data-parallel wrapper that all-reduces gradients with `torch.distributed`
  (`gloo` on CPU, `nccl` on GPU), launched with `torchrun --nproc_per_node=2`.
- Test: after one step, two processes with half-batches give the same weights as one
  process with the full batch.

### 3.5 Tensor and pipeline parallelism

**CS336:** [L07](cs336/lectures.md#l07-parallelism-part-1), [L08](cs336/lectures.md#l08-parallelism-part-2) · A2 `communication_accounting` ([course map](cs336/README.md#plan-section--course-material))

Study only. Optional: a two-process column/row-parallel MLP that matches the
single-process output.

### 3.6 Memory-efficient attention

**CS336:** [L05](cs336/lectures.md#l05-gpus-tpus), [L06](cs336/lectures.md#l06-kernels-triton) · A2 §1.2–1.3 `pytorch_attention`, `flash_forward`, `flash_backward` ([course map](cs336/README.md#plan-section--course-material))

Files: `model/attention.py` (`tiled_attention`) · slug `flash-attention`

- A pure-PyTorch tiled attention using the online softmax, matching standard attention.
  It shows the algorithm; it is not a fast kernel. A Triton kernel is a stretch goal.

### 3.7 Inference batching and KV-cache memory

**CS336:** [L10](cs336/lectures.md#l10-inference) · A1 §6 `decoding` ([course map](cs336/README.md#plan-section--course-material))

Files: `systems/bench_inference.py` · slug `inference` · used by **E5**

- Tokens per second for cached and uncached generation across prompt lengths and
  batch sizes, and measured against predicted KV-cache bytes.

### M4 Systems (end of week 3)

The profiler, a predicted-versus-measured memory budget (E6), a two-process
distributed run (E7) and cached-versus-uncached inference (E5) are all in place.

---

## Experiments

Each experiment lives in `experiments/eNN-<slug>/` and follows the
[experiment protocol](../experiments/README.md). Write the hypothesis before running.

| ID | Week | Question | Independent variable | Held fixed | Measurement |
| --- | --- | --- | --- | --- | --- |
| E1 | 0 | Why scale by 1/√d_k? | d_k; scaled versus unscaled | random Q, K, V; seed | softmax entropy, ‖∂L/∂S‖, max probability |
| E2 | 2 | Does RMSNorm match LayerNorm? | norm type (plus one high learning rate) | model, data, tokens, schedule | validation loss, loss spikes, gradient-norm variance |
| E3 | 2 | Which schedule converges fastest? | constant / cosine / warmup-stable-decay | model, peak learning rate, tokens | steps to a target validation loss; final loss |
| E4 | 2 | Width or depth at equal compute? | 3 shapes at equal FLOPs | tokens, data, schedule | validation loss at equal compute |
| E5 | 3 | How much does the KV cache buy? | cache on/off, sequence length, batch | model, hardware | tokens/s, memory |
| E6 | 3 | Can I predict peak memory? | batch, sequence length, precision | model | predicted versus measured bytes |
| E7 | 3 | Is my data parallelism correct and fast? | 1 versus 2 processes | global batch, seed | weight difference after N steps; throughput |
| E8 | 2 | Optional: does data quality matter at this scale? | filtered versus unfiltered | tokens, model | validation loss on a clean held-out set |

E2, E3 and E4 are the three controlled ablations the month requires. Use at least two
seeds per arm and report the spread, not only the mean.

---

## Milestones

| Milestone | Due | Evidence |
| --- | --- | --- |
| M0 Foundation | done | Repository layout, CI, bigram baseline |
| [M1 Representation](#m1-representation-end-of-week-0) | end of week 0 | BPE, attention fwd/bwd tests, E1 |
| [M2 Architecture](#m2-architecture-end-of-week-1) | end of week 1 | `TransformerLM`, parameter count test, KV-cache test |
| [M3 Trained model](#m3-trained-model-end-of-week-2) | end of week 2 | Trained model, E2–E4 |
| [M4 Systems](#m4-systems-end-of-week-3) | end of week 3 | Profiler, E5–E7 |
| [M5 Graduation](#m5-graduation) | end of month | `docs/report.md` |

### M5 Graduation

Write `docs/report.md`, the page a reader of this public repository should open first
after the README. Every claim links to code or an experiment.

1. **Model:** the architecture diagram and the configuration, with each choice linked to
   its note.
2. **Parameter count:** derived by hand, then checked against `count_params`.
3. **Memory:** the training budget (E6) and inference KV-cache memory (E5), predicted
   versus measured.
4. **Training:** loss curves, hardware, tokens, time and samples.
5. **Argument:** one architectural choice, defended with an ablation (E2 or a new one)
   that uses multiple seeds and states its limits.

## After Month 2

The remaining CS336 assignments extend the same codebase (details in
[the assignment index](cs336/assignments.md)):
[2 · Systems](https://github.com/stanford-cs336/assignment2-systems) (Triton
FlashAttention, sharded optimizer),
[3 · Scaling](https://github.com/stanford-cs336/assignment3-scaling) (fit a scaling law
and predict a held-out run),
[4 · Data](https://github.com/stanford-cs336/assignment4-data) (filtering and
deduplication) and
[5 · Alignment](https://github.com/stanford-cs336/assignment5-alignment) (SFT and RL
with verifiable rewards).
