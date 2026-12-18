# Study plan · Month 2, weeks 0–3

What to **understand**. Its companion, the [build plan](build-plan.md), says what to
**implement and measure**. Both documents use the same numbered headings, so
`study-plan.md#04-scaled-dot-product-attention` and
`build-plan.md#04-scaled-dot-product-attention` are the two halves of one component.
The [component map](../README.md#component-map) links every number to its note, code,
tests and experiments.

The backbone is [Stanford CS336](https://cs336.stanford.edu/). Use its lectures for
explanations and the
[Assignment 1 handout](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)
for precise specifications. The [CS336 course map](cs336/README.md) lists every lecture,
video and assignment problem, and each section below opens with its **CS336** line.
This is independent study. If you take CS336 for credit,
follow the course rules on AI assistance and submissions.

## How to work through a component

1. Read the listed sources and the component's questions below.
2. Copy [`notes/_template.md`](notes/_template.md) to `notes/<slug>.md` (the slug is
   in the [component map](../README.md#component-map)) and answer the questions there
   **before** writing code. Short and wrong is fine; you will correct it.
3. Do the paper exercise, then switch to the [build plan](build-plan.md) section with
   the same number.
4. After the tests and any experiment pass, return to the note and fix what the code
   taught you. Link the experiment result that supports each claim.

For every architectural component (0.2–1.7) answer the same **three questions**:

- **Problem:** what failure or cost motivated it? What did people use before?
- **Property:** what mathematical or computational property changes? Think in terms of
  shapes, variance, invariances, FLOPs, memory and parameter count.
- **Isolating experiment:** what is the smallest controlled experiment that would show
  its contribution? Name the independent variable, what you hold fixed and the metric.

Training and systems topics (weeks 2–3) have their own questions instead.

---

## Week 0 · Representation and attention

**Goal:** turn text into token IDs and token IDs into vectors that can attend to each
other, and know the attention gradient well enough to predict when it breaks.

**Read:** Sennrich et al., [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909) (BPE) ·
Press & Wolf, [Using the Output Embedding to Improve Language Models](https://arxiv.org/abs/1608.05859) (weight tying) ·
Vaswani et al., [Attention Is All You Need](https://arxiv.org/abs/1706.03762) §3.2–3.5 only (the full read is in week 1) ·
CS336 [L01 tokenization](cs336/lectures.md#l01-overview-tokenization) and
[L03 architectures](cs336/lectures.md#l03-architectures-hyperparameters).

**Warm-up:** run the [bigram baseline](notes/bigram.md) and work its exercises. It
introduces bits per byte, the metric that lets you compare models with different
tokenizers.

### 0.1 Byte-pair encoding

**CS336:** [L01](cs336/lectures.md#l01-overview-tokenization) · A1 §2 `unicode1`, `unicode2`, `train_bpe`, `tokenizer`, `tokenizer_experiments` ([course map](cs336/README.md#plan-section--course-material))

Concepts: UTF-8 bytes as the base alphabet, pre-tokenization, pair counts, merge order,
special tokens, compression ratio (bytes per token).

- **Problem:** why not characters, bytes or whole words? What goes wrong with each for
  vocabulary size, sequence length and unseen words?
- **Property:** how does vocabulary size trade embedding parameters against sequence
  length, and so against attention cost?
- **Isolating experiment:** with the model fixed, how would you compare two vocabulary
  sizes fairly? (Hint: per-token loss is not comparable across tokenizers.)

**Paper exercise:** count adjacent pairs in `aaaaa`, counting overlapping occurrences.
Then do one left-to-right merge pass of `aa`. Explain why the occurrence count differs
from the number of replacements. This becomes the first test in the build plan.

### 0.2 Embeddings and weight tying

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (parameter counting), [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.3 `linear`, `embedding`. A1 uses an untied LM head; tying is this repo's addition ([course map](cs336/README.md#plan-section--course-material))

Concepts: embedding lookup as a one-hot matrix product, the LM head as its transpose,
initialization scale.

- **Problem:** at small scale, what share of parameters sits in the input and output
  embeddings? Compute it for a 15M-parameter model with a 10k vocabulary.
- **Property:** with tied weights, what gradient does the shared matrix receive, and
  from where?
- **Isolating experiment:** tied versus untied at an equal non-embedding parameter
  count. What metric, and what would you hold fixed?

### 0.3 Positional encoding

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §7.3 `no_pos_emb` (ablation) ([course map](cs336/README.md#plan-section--course-material))

Concepts: permutation equivariance of attention, sinusoidal and learned absolute
positions, relative position. RoPE comes in 1.3.

- **Problem:** prove that self-attention without positions is permutation-equivariant.
  What can such a model not learn?
- **Property:** what does adding a position vector to a token embedding do to the dot
  product q·k? Expand the product and name each term.
- **Isolating experiment:** a synthetic task that is impossible without positions,
  such as copying or reversing a sequence.

### 0.4 Scaled dot-product attention

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.4 `softmax`, `scaled_dot_product_attention` ([course map](cs336/README.md#plan-section--course-material))

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

- **Problem:** what did attention replace in sequence models, and why does it
  parallelize across positions?
- **Property:** cost in FLOPs and memory as a function of sequence length *T* and
  width *d*. Which term dominates at *T*=256, *d*=384? At *T*=8192?
- **Isolating experiment:** see the scaling investigation below.

**Derivation D1 · forward and backward.** Write *S = QKᵀ/√d_k*, *P = softmax(S)* row-wise
and *O = PV*. Given *dO = ∂L/∂O*, derive *dV*, *dP*, *dS*, *dQ* and *dK*. Do the
softmax Jacobian for one row first, then vectorize. Write the derivation in
`notes/attention.md`; the build plan checks it against autograd.

<details>
<summary>Check your result</summary>

*dV = Pᵀ dO*, *dP = dO Vᵀ*,
*dS = P ⊙ (dP − rowsum(dP ⊙ P))* (the row sum is broadcast across columns),
*dQ = dS K / √d_k*, *dK = dSᵀ Q / √d_k*.

</details>

**Investigation I1 · why 1/√d_k matters.** Assume the entries of *q* and *k* are
independent with mean 0 and variance 1.

1. Show that Var(q·k) = d_k. What happens to the logits as d_k grows without scaling?
2. What does softmax do to a row whose logits have a standard deviation of 30? Use the
   softmax Jacobian, *diag(p) − ppᵀ*, to say what happens to the gradient that
   reaches *S*.
3. Predict the curves before you run [experiment E1](build-plan.md#experiments):
   attention entropy and ‖dS‖ against d_k, with and without scaling.
4. Is 1/√d_k the only fix? Compare it with other ways to keep logits bounded, such as
   QK-norm or a temperature, and say what each one changes.

### 0.5 Multi-head attention

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.5 `multihead_self_attention` ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what can *h* heads of width *d/h* represent that one head of width *d*
  cannot? Think about how many different attention patterns one layer can mix.
- **Property:** show that parameters and FLOPs are the same as one wide head. What
  changes instead?
- **Isolating experiment:** vary *h* at a fixed *d*. What should stay fixed, and which
  metric would reveal a difference?

### 0.6 Causal masking

**CS336:** A1 §3.4.5 `multihead_self_attention` ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what leaks without a mask, and why would the training loss look
  excellent while generation fails?
- **Property:** why mask with −∞ before the softmax rather than zero out *P*
  afterwards? What happens to the row sums in each case?
- **Isolating experiment:** a test rather than an ablation. Change a suffix of the input
  and check that every earlier logit stays identical.

**Week 0 checkpoint (answer from memory):** Why does the gradient through softmax
vanish when logits are large? Where in a 15M model do the parameters sit? What exactly
does the causal mask guarantee?

---

## Week 1 · Modern transformer architecture

**Goal:** know why a 2023-era decoder (LLaMA-style) differs from the 2017 transformer,
component by component, and what each change buys.

**Read in this order:**

1. Vaswani et al. 2017, [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. Su et al. 2021, [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
3. Touvron et al. 2023, [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971)
4. Ainslie et al. 2023, [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)

Supporting, read the relevant section when you reach the component:
Xiong et al., [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745) (pre-norm) ·
Zhang & Sennrich, [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) ·
Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) ·
Shazeer, [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150) (multi-query attention).

Write one page per paper in [`papers/`](papers/_template.md). Each paper note should end
with the components it introduced and a link to their notes.

### 1.1 Residual connections and pre-norm

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4 `transformer_block`; §7.3 `pre_norm_ablation` ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** why did deep post-norm transformers need learning-rate warmup to train
  at all?
- **Property:** in pre-norm, trace the path from the loss to the first layer that
  passes through no normalization or weight matrix. What does that do to gradient
  magnitude at initialization?
- **Isolating experiment:** pre-norm versus post-norm at increasing depth, with and
  without warmup. Measure divergence rate and the gradient norm per layer.

### 1.2 RMSNorm

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.1 `rmsnorm`; §7.3 `layer_norm_ablation` (removes the norm, unlike our E2) ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what does LayerNorm compute that RMSNorm drops, and why was that thought
  to be safe?
- **Property:** which invariances are lost (re-centering) and kept (re-scaling)? Count
  the FLOPs and parameters saved.
- **Isolating experiment:** this is [ablation E2](build-plan.md#experiments). Write your
  hypothesis in the note before you run it.

### 1.3 Rotary positional embeddings

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.3 `rope` ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what is wrong with absolute positions added to the input, for
  extrapolation and for relative reasoning?
- **Property:** show that ⟨R_m q, R_n k⟩ depends only on q, k and m − n. Why does the
  rotation not change the vector norm? Why is it applied to *q* and *k* but not *v*?
- **Isolating experiment:** RoPE versus learned absolute positions, evaluated on
  sequences longer than the training length.

### 1.4 SwiGLU

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.4.2 `positionwise_feedforward`; §7.3 `swiglu_ablation` ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what does a gate add over a plain ReLU or GELU MLP?
- **Property:** SwiGLU has three matrices instead of two. Why does LLaMA use
  d_ff ≈ (8/3)·d instead of 4·d? Show that the parameter count matches.
- **Isolating experiment:** SwiGLU versus GELU MLP at an equal parameter count.

### 1.5 Grouped-query attention

**CS336:** [L10](cs336/lectures.md#l10-inference) (shrinking the KV cache), [L04](cs336/lectures.md#l04-attention-alternatives-and-mixture-of-experts) · Not in A1 ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** in autoregressive decoding, what limits throughput: FLOPs or memory
  traffic? Which tensor is the culprit?
- **Property:** write the KV-cache size for MHA, GQA with *g* groups and MQA. How do
  parameters and FLOPs change?
- **Isolating experiment:** quality (validation loss) against KV-cache bytes as the
  number of KV heads varies from *h* down to 1.

### 1.6 KV caching

**CS336:** [L10](cs336/lectures.md#l10-inference) · Not in A1; A1 §6 `decoding` is the uncached baseline ([course map](cs336/README.md#plan-section--course-material))

- **Problem:** what work does naive generation repeat at every step?
- **Property:** the per-token cost of generation with and without a cache, as a function
  of the current length *t*. What does the cache trade?
- **Isolating experiment:** a correctness test (cached and uncached logits are equal) and
  a speed benchmark ([E5](build-plan.md#experiments)).

### 1.7 Decoder-only transformer

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) · A1 §3.1, §3.5 `transformer_lm`, `transformer_accounting` ([course map](cs336/README.md#plan-section--course-material))

Assemble the block and the model, then derive the parameter count by hand for your
configuration before the code computes it.

- What is each tensor's shape at every line of the forward pass?
- Which components from 2017 survive unchanged in LLaMA, and which were replaced?
- Which single change from 2017 do you expect matters most at 15M parameters? Write it
  down now; this is a candidate for your graduation argument.

**Week 1 checkpoint:** For each of 1.1–1.5, can you state the problem, the property
and the experiment in one sentence each, without notes?

---

## Week 2 · Training and scaling

**Goal:** train a 10–30M-parameter model reliably, and be able to explain every number
in the training configuration.

**Read:** Loshchilov & Hutter, [Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) (AdamW) ·
Micikevicius et al., [Mixed Precision Training](https://arxiv.org/abs/1710.03740) ·
Eldan & Li, [TinyStories](https://arxiv.org/abs/2305.07759) (the suggested dataset) ·
CS336 [L02 resource accounting](cs336/lectures.md#l02-pytorch-einops-resource-accounting) and
[L09](cs336/lectures.md#l09-scaling-laws-part-1)/[L11](cs336/lectures.md#l11-scaling-laws-part-2) scaling laws.

Each topic below has its own questions to answer in `notes/<slug>.md`.

### 2.1 Training loop and data pipeline

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 §4.1–4.3 `cross_entropy`, `adamw`; §5 `data_loading`, `checkpointing`, `training_together` ([course map](cs336/README.md#plan-section--course-material))

Cross-entropy from logits in a numerically stable way, AdamW, random contiguous-window
batches from a token array, checkpoint and resume.

- Why subtract the row maximum before exponentiating? Show the two expressions are equal.
- What exactly does decoupled weight decay change compared with L2 regularization in Adam?
- What must a checkpoint contain so that a resumed run is bit-identical to an
  uninterrupted one?

### 2.2 Learning-rate schedules and warmup

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters), [L11](cs336/lectures.md#l11-scaling-laws-part-2) · A1 §4.4 `learning_rate_schedule`; §4.2 `learning_rate_tuning`; §7.2 `learning_rate` ([course map](cs336/README.md#plan-section--course-material))

- Why does Adam need warmup? Think about its second-moment estimate in the first steps.
- Linear warmup with cosine decay versus warmup-stable-decay: what does each assume about
  when the run will end?
- Predict the ranking of convergence speed before you run [ablation E3](build-plan.md#experiments).

### 2.3 Batch size and gradient accumulation

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 §7.2 `batch_size_experiment` ([course map](cs336/README.md#plan-section--course-material))

- Show that accumulating *k* micro-batches equals one batch *k* times larger. What must
  you do with the loss scale? What about anything that depends on the batch, such as
  a norm layer?
- What is the critical batch size, and what happens to tokens-to-target past it?

### 2.4 Mixed precision

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting), [L05](cs336/lectures.md#l05-gpus-tpus) · A2 `mixed_precision_accumulation`, `benchmarking_mixed_precision` ([course map](cs336/README.md#plan-section--course-material))

- fp32, fp16 and bf16: compare their exponent and mantissa bits. Why does fp16 need loss
  scaling and bf16 usually not?
- Which operations should stay in fp32 (reductions, softmax, norms, the optimizer
  state), and why?

### 2.5 Gradient clipping and instability

**CS336:** [L03](cs336/lectures.md#l03-architectures-hyperparameters) (stability tricks) · A1 §4.5 `gradient_clipping`; §7.2.3 debugging tips ([course map](cs336/README.md#plan-section--course-material))

- What do loss spikes look like in the gradient norm, the update-to-weight ratio and
  attention logits? List the usual causes.
- Clipping by global norm: what does it preserve that clipping each value does not?

### 2.6 Data quality

**CS336:** [L13](cs336/lectures.md#l13-data-sources-datasets), [L14](cs336/lectures.md#l14-data-filtering-deduplication-mixing-synthetic-data) · A4 (after Month 2) ([course map](cs336/README.md#plan-section--course-material))

- Design two versions of the same dataset that differ only in quality (for example,
  deduplicated and not, or filtered and not). How do you keep the token budget equal?
- How do you make sure no validation text leaks into training?

### 2.7 Model size versus training tokens

**CS336:** [L09](cs336/lectures.md#l09-scaling-laws-part-1), [L11](cs336/lectures.md#l11-scaling-laws-part-2), [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (6ND) · A1 `transformer_accounting`, `adamw_accounting`; A3 (after Month 2) ([course map](cs336/README.md#plan-section--course-material))

- Use the approximation C ≈ 6·N·D for training compute. For your budget, what *N* and
  *D* follow from roughly 20 tokens per parameter? You will read the source for this
  rule, Chinchilla, in week 3.
- Why do the width-versus-depth comparisons in [E4](build-plan.md#experiments) need equal
  compute rather than equal parameters?

**Week 2 checkpoint:** Given a loss curve with a spike at step 3,000, list what you
would check first and why.

---

## Week 3 · Systems and inference

**Goal:** predict time and memory before you run, then measure to check the prediction.

**Read:** Dao et al., [FlashAttention](https://arxiv.org/abs/2205.14135) ·
Hoffmann et al., [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Chinchilla) ·
Horace He, [Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) ·
CS336 [L05 GPUs](cs336/lectures.md#l05-gpus-tpus), [L06 kernels](cs336/lectures.md#l06-kernels-triton),
[L07](cs336/lectures.md#l07-parallelism-part-1)/[L08](cs336/lectures.md#l08-parallelism-part-2) parallelism and [L10 inference](cs336/lectures.md#l10-inference).
Optional: Shoeybi et al., [Megatron-LM](https://arxiv.org/abs/1909.08053) (tensor parallelism) ·
Kwon et al., [PagedAttention](https://arxiv.org/abs/2309.06180) (inference batching) ·
[How to Scale Your Model](https://jax-ml.github.io/scaling-book/).

### 3.1 GPU memory hierarchy and arithmetic intensity

**CS336:** [L05](cs336/lectures.md#l05-gpus-tpus), [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) (roofline), [L06](cs336/lectures.md#l06-kernels-triton) ([course map](cs336/README.md#plan-section--course-material))

- Order registers, shared memory/L1, L2 and HBM by capacity and bandwidth, using real
  numbers for one GPU you might use.
- Compute the arithmetic intensity (FLOPs per byte) of a d×d matmul, of an elementwise
  GELU and of softmax. Using the roofline model, which are memory-bound?

### 3.2 Profiling

**CS336:** [L06](cs336/lectures.md#l06-kernels-triton) · A2 §1.1 `benchmarking_script`, `nsys_profile` ([course map](cs336/README.md#plan-section--course-material))

- What is the difference between wall-clock timing, CUDA events and the PyTorch
  profiler? Why do GPU timings need warm-up and synchronization?
- In your model's training step, which operations do you expect to dominate time? Write
  the guess down, then compare it with the profile.

### 3.3 Memory budget

**CS336:** [L02](cs336/lectures.md#l02-pytorch-einops-resource-accounting) · A1 `adamw_accounting`; A2 `memory_profiling` ([course map](cs336/README.md#plan-section--course-material))

- List every consumer of training memory: parameters, gradients, optimizer state,
  activations and temporary buffers. Give bytes per parameter for fp32 AdamW and for
  mixed precision.
- Derive activation memory per layer as a function of batch *B*, sequence *T*, width *d*
  and heads *h*. Which term grows with T²?

### 3.4 Data parallelism and all-reduce

**CS336:** [L07](cs336/lectures.md#l07-parallelism-part-1) · A2 §2 `distributed_communication_single_node`, `naive_ddp`, `ddp_overlap_*` ([course map](cs336/README.md#plan-section--course-material))

- Explain ring all-reduce. How many bytes does each worker send, and why does that barely
  depend on the number of workers?
- Why is two-process data-parallel training mathematically equivalent to single-process
  training with the combined batch?

### 3.5 Tensor and pipeline parallelism

**CS336:** [L07](cs336/lectures.md#l07-parallelism-part-1), [L08](cs336/lectures.md#l08-parallelism-part-2) · A2 `communication_accounting` ([course map](cs336/README.md#plan-section--course-material))

Study only; you will not implement these this month.

- How does Megatron split the MLP and attention across devices, and where are the
  communication points?
- What is a pipeline bubble, and how do micro-batches reduce it?

### 3.6 Memory-efficient attention

**CS336:** [L05](cs336/lectures.md#l05-gpus-tpus), [L06](cs336/lectures.md#l06-kernels-triton) · A2 §1.2–1.3 `pytorch_attention`, `flash_forward`, `flash_backward` ([course map](cs336/README.md#plan-section--course-material))

- Why is standard attention memory-bound? Which T×T tensors does it write to HBM?
- Derive the online-softmax update that lets FlashAttention process *K* and *V* in tiles.
  Why does the backward pass recompute instead of storing *P*?

### 3.7 Inference batching and KV-cache memory

**CS336:** [L10](cs336/lectures.md#l10-inference) · A1 §6 `decoding` ([course map](cs336/README.md#plan-section--course-material))

- KV-cache bytes = 2 · layers · kv_heads · d_head · T · B · bytes per value. Compute it
  for your model and for a 7B LLaMA at T=4096.
- Why does batching help decoding throughput much more than prefill throughput? What does
  continuous batching fix?

**Week 3 checkpoint:** Before running anything, predict your model's peak training memory
and step time. How far off were you, and why?

---

## Graduation

You should be able to do all of this without notes, and back each claim with a link to
code or an experiment in this repository.

- Build a GPT-style model from scratch and explain every component.
- Calculate its approximate parameter count.
- Explain its memory consumption during training and inference.
- Train it.
- Make an experimentally supported argument about one architectural choice.

The [build plan](build-plan.md#m5-graduation) defines the report that collects this
evidence.
