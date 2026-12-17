# Build plan · Month 2, weeks 5–8

What to **implement and measure**. Its companion, the [study plan](study-plan.md), says
what to understand. Both use the same numbered headings, so each section here has a
partner with the same anchor in the study plan. The
[component map](../README.md#component-map) tracks status.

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

Tests and the week 5–6 work need only a CPU. A 10–30M-parameter model trained for a few
hundred million tokens wants a single GPU, such as a cloud notebook or a rented card.
Apple-silicon `mps` also works for slower runs. The two-process distributed run in
week 8 can use the `gloo` backend on CPU, so it does not need two GPUs. Record the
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

## Week 5 · Representation and attention

### 5.1 Byte-pair encoding

Files: `tokenizer/bpe.py` · `tests/tokenizer/test_bpe.py` · slug `bpe`

- `train_bpe(text, vocab_size, special_tokens) -> (vocab, merges)`: byte-level, with
  regex pre-tokenization (the GPT-2 pattern) so that merges never cross a pre-token.
- `Tokenizer.encode` / `decode` / `save` / `load`.
- Tests, in this order: the `aaaaa` pair-count exercise from the study plan; tie-breaking
  between equal counts; merges never crossing document boundaries or special tokens;
  round-trip of multilingual text, emoji, whitespace runs and special tokens.
- **Done when** it trains a 10k vocabulary on a 10 MB TinyStories sample and reports
  bytes per token and encode throughput (write both into `notes/bpe.md`).

### 5.2 Embeddings and weight tying

Files: `model/layers.py` · slug `embedding`

- `Linear` and `Embedding` as `nn.Module`s with explicit `nn.Parameter`s and
  truncated-normal initialization.
- Tests: shapes; equality with a one-hot matrix product; with tying on, one shared
  tensor and gradient flowing into it from both ends.

### 5.3 Positional encoding

Files: `model/positional.py` · slug `positional`

- Sinusoidal and learned absolute positional embeddings, used until RoPE lands in 6.3
  and kept for comparison afterwards.
- Test: attention without positions is permutation-equivariant, and with positions it
  is not.

### 5.4 Scaled dot-product attention

Files: `model/attention.py` · slug `attention`

- `softmax(x, dim)` (stable) and `scaled_dot_product_attention(q, k, v, mask)`.
- `attention_backward(q, k, v, d_out)`: your derivation D1 written as code.
- Tests: forward equals `F.scaled_dot_product_attention`; `attention_backward` equals
  autograd; softmax stays finite on logits of ±1e4.
- **Experiment E1** (below) closes the week.

### 5.5 Multi-head attention

Files: `model/attention.py` · slug `multi-head-attention`

- `MultiHeadSelfAttention(d_model, n_heads)` with one fused QKV projection, using
  `einops` or explicit reshapes.
- Test: matches a per-head loop implementation.

### 5.6 Causal masking

Files: `model/attention.py` · slug `causal-mask`

- Test: changing tokens after position *t* leaves logits at positions ≤ *t* unchanged.

### M1 Representation (end of week 5)

BPE trains and round-trips; attention forward and backward match references; E1 is
written up; `notes/attention.md` holds derivation D1.

---

## Week 6 · Modern transformer architecture

### 6.1 Residual connections and pre-norm

Files: `model/transformer.py` (`Block`) · slug `pre-norm`

- `Block` with `norm="pre" | "post"` so that ablations can switch it from config.

### 6.2 RMSNorm

Files: `model/norm.py` · slug `rmsnorm`

- `RMSNorm` and `LayerNorm`, both from scratch, behind one `make_norm(kind)` factory.
  E2 depends on that switch.
- Tests: match the formulas on a hand example; fp32 upcast inside when input is bf16.

### 6.3 Rotary positional embeddings

Files: `model/rope.py` · slug `rope`

- Precomputed cos/sin buffers; applied to *q* and *k* only.
- Tests: norm preserved; ⟨R_m q, R_n k⟩ unchanged when *m* and *n* shift by the same
  offset.

### 6.4 SwiGLU

Files: `model/ffn.py` · slug `swiglu`

- `SwiGLU(d_model, d_ff)` and a `GeluMLP` for comparison; `d_ff` defaults to
  8/3 · d_model rounded to a multiple of 64.

### 6.5 Grouped-query attention

Files: `model/attention.py` · slug `gqa`

- Add `n_kv_heads` to `MultiHeadSelfAttention`: `n_kv_heads = n_heads` is MHA, `1`
  is MQA.
- Test: GQA with `n_kv_heads = n_heads` equals MHA given the same weights.

### 6.6 KV caching

Files: `model/kv_cache.py`, `training/generate.py` · slug `kv-cache`

- Preallocated cache per layer; `generate(model, prompt, max_new_tokens,
  temperature, top_p, use_cache)`.
- Test: cached and uncached generation produce identical logits at every step
  (`torch.allclose` in fp32).

### 6.7 Decoder-only transformer

Files: `model/transformer.py` (`TransformerLM`, `ModelConfig`) · slug `transformer`

- Every architectural choice from 6.1–6.5 is a `ModelConfig` field, so an ablation is a
  one-line config change.
- `systems/accounting.py::count_params(config)` computes the count analytically. A test
  checks that it equals `sum(p.numel() for p in model.parameters())`.
- Reference configuration, about 14.5M parameters with a tied 10k vocabulary:
  `d_model=384, n_layers=6, n_heads=6, d_ff=1024, vocab=10000, context=256`.
  Per layer that is 4d² for attention, 3·d·d_ff for SwiGLU and 2d for the norms.

### M2 Architecture (end of week 6)

`TransformerLM` overfits a single batch to near-zero loss; the analytical parameter
count matches; KV-cache generation matches uncached; every week 5–6 note answers the
three questions.

---

## Week 7 · Training and scaling

### 7.1 Training loop and data pipeline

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

### 7.2 Learning-rate schedules and warmup

Files: `training/schedule.py` · slug `lr-schedule` · used by **E3**

- Constant, linear warmup with cosine decay, and warmup-stable-decay, all as pure
  functions of the step.

### 7.3 Batch size and gradient accumulation

Files: `training/train.py` · slug `grad-accum`

- `micro_batch_size` and `grad_accum_steps` in config. Test: *k* accumulated
  micro-batches give the same gradient as one batch of *k*× size.

### 7.4 Mixed precision

Files: `training/train.py` · slug `mixed-precision`

- `torch.autocast` with bf16; fp32 master weights and optimizer state. Record the
  speed and memory difference against fp32 in `notes/mixed-precision.md`.

### 7.5 Gradient clipping and instability

Files: `training/optim.py` · slug `grad-clip`

- Global-norm clipping. Log the gradient norm before clipping and the fraction of steps
  that were clipped.

### 7.6 Data quality

Slug `data-quality`. Optional experiment E8: train on a deduplicated subset and on an
unfiltered subset of the same token count.

### 7.7 Model size versus training tokens

Slug `scaling`. `systems/accounting.py::flops_per_token(config)` (≈ 6N plus attention)
sets equal-compute budgets for **E4**.

### M3 Trained model (end of week 7)

A 10–30M model trained on TinyStories with a clean loss curve and coherent samples. E2,
E3 and E4 are written up, each with at least two seeds per arm.

---

## Week 8 · Systems and inference

### 8.1 GPU memory hierarchy and arithmetic intensity

Slug `arithmetic-intensity`. A short script that benchmarks a matmul and an elementwise
op across sizes and plots achieved FLOP/s against arithmetic intensity on a roofline.

### 8.2 Profiling

Files: `systems/profile.py` · slug `profiling`

- `python -m lm_scratch.systems.profile --config ...`: times forward, backward and
  optimizer step separately with warm-up and synchronization, and exports a
  `torch.profiler` trace. Report the top operations by time.

### 8.3 Memory budget

Files: `systems/accounting.py` · slug `memory-budget` · used by **E6**

- `memory_budget(config, batch, dtype)` returns parameters, gradients, optimizer state
  and estimated activations in bytes, **before** anything is allocated.

### 8.4 Data parallelism and all-reduce

Files: `systems/ddp.py` · slug `ddp` · used by **E7**

- Your own data-parallel wrapper that all-reduces gradients with `torch.distributed`
  (`gloo` on CPU, `nccl` on GPU), launched with `torchrun --nproc_per_node=2`.
- Test: after one step, two processes with half-batches give the same weights as one
  process with the full batch.

### 8.5 Tensor and pipeline parallelism

Study only. Optional: a two-process column/row-parallel MLP that matches the
single-process output.

### 8.6 Memory-efficient attention

Files: `model/attention.py` (`tiled_attention`) · slug `flash-attention`

- A pure-PyTorch tiled attention using the online softmax, matching standard attention.
  It shows the algorithm; it is not a fast kernel. A Triton kernel is a stretch goal.

### 8.7 Inference batching and KV-cache memory

Files: `systems/bench_inference.py` · slug `inference` · used by **E5**

- Tokens per second for cached and uncached generation across prompt lengths and
  batch sizes, and measured against predicted KV-cache bytes.

### M4 Systems (end of week 8)

The profiler, a predicted-versus-measured memory budget (E6), a two-process
distributed run (E7) and cached-versus-uncached inference (E5) are all in place.

---

## Experiments

Each experiment lives in `experiments/eNN-<slug>/` and follows the
[experiment protocol](../experiments/README.md). Write the hypothesis before running.

| ID | Week | Question | Independent variable | Held fixed | Measurement |
| --- | --- | --- | --- | --- | --- |
| E1 | 5 | Why scale by 1/√d_k? | d_k; scaled versus unscaled | random Q, K, V; seed | softmax entropy, ‖∂L/∂S‖, max probability |
| E2 | 7 | Does RMSNorm match LayerNorm? | norm type (plus one high learning rate) | model, data, tokens, schedule | validation loss, loss spikes, gradient-norm variance |
| E3 | 7 | Which schedule converges fastest? | constant / cosine / warmup-stable-decay | model, peak learning rate, tokens | steps to a target validation loss; final loss |
| E4 | 7 | Width or depth at equal compute? | 3 shapes at equal FLOPs | tokens, data, schedule | validation loss at equal compute |
| E5 | 8 | How much does the KV cache buy? | cache on/off, sequence length, batch | model, hardware | tokens/s, memory |
| E6 | 8 | Can I predict peak memory? | batch, sequence length, precision | model | predicted versus measured bytes |
| E7 | 8 | Is my data parallelism correct and fast? | 1 versus 2 processes | global batch, seed | weight difference after N steps; throughput |
| E8 | 7 | Optional: does data quality matter at this scale? | filtered versus unfiltered | tokens, model | validation loss on a clean held-out set |

E2, E3 and E4 are the three controlled ablations the month requires. Use at least two
seeds per arm and report the spread, not only the mean.

---

## Milestones

| Milestone | Due | Evidence |
| --- | --- | --- |
| M0 Foundation | done | Repository layout, CI, bigram baseline |
| [M1 Representation](#m1-representation-end-of-week-5) | end of week 5 | BPE, attention fwd/bwd tests, E1 |
| [M2 Architecture](#m2-architecture-end-of-week-6) | end of week 6 | `TransformerLM`, parameter count test, KV-cache test |
| [M3 Trained model](#m3-trained-model-end-of-week-7) | end of week 7 | Trained model, E2–E4 |
| [M4 Systems](#m4-systems-end-of-week-8) | end of week 8 | Profiler, E5–E7 |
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

The remaining CS336 assignments extend the same codebase:
[2 · Systems](https://github.com/stanford-cs336/assignment2-systems) (Triton
FlashAttention, sharded optimizer),
[3 · Scaling](https://github.com/stanford-cs336/assignment3-scaling) (fit a scaling law
and predict a held-out run),
[4 · Data](https://github.com/stanford-cs336/assignment4-data) (filtering and
deduplication) and
[5 · Alignment](https://github.com/stanford-cs336/assignment5-alignment) (SFT and RL
with verifiable rewards).
