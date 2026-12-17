# CS336 lectures · Spring 2026

Back to the [course map](README.md). Every lecture is on the
[Spring 2026 YouTube playlist](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV),
in schedule order. **Exec** lectures are Python programs you step through in the browser
(source: `lecture_NN.py` in [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures)).
**Slides** lectures are PDFs in the same repo.

| # | Lecture | Lecturer | Format | Plan sections |
| --- | --- | --- | --- | --- |
| [L01](#l01-overview-tokenization) | Overview, tokenization | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_01) | 0.1 |
| [L02](#l02-pytorch-einops-resource-accounting) | PyTorch (einops), resource accounting | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_02) | 0.2, 2.1, 2.3, 2.4, 2.7, 3.1, 3.3 |
| [L03](#l03-architectures-hyperparameters) | Architectures, hyperparameters | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) | 0.3–0.5, 1.1–1.4, 1.7, 2.2, 2.5 |
| [L04](#l04-attention-alternatives-and-mixture-of-experts) | Attention alternatives and mixture of experts | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) | 1.5 (context) |
| [L05](#l05-gpus-tpus) | GPUs, TPUs | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_05.pdf) | 2.4, 3.1, 3.6 |
| [L06](#l06-kernels-triton) | Kernels, Triton | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_06) | 3.1, 3.2, 3.6 |
| [L07](#l07-parallelism-part-1) | Parallelism | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_07) | 3.4, 3.5 |
| [L08](#l08-parallelism-part-2) | Parallelism | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_08.pdf) | 3.5 |
| [L09](#l09-scaling-laws-part-1) | Scaling laws | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf) | 2.7 |
| [L10](#l10-inference) | Inference | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_10) | 1.5, 1.6, 3.7 |
| [L11](#l11-scaling-laws-part-2) | Scaling laws | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) | 2.2, 2.7 |
| [L12](#l12-evaluation) | Evaluation | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_12) | M5 report |
| [L13](#l13-data-sources-datasets) | Data: sources, datasets | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_13) | 2.6 |
| [L14](#l14-data-filtering-deduplication-mixing-synthetic-data) | Data: filtering, deduplication, mixing, synthetic data | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_14) | 2.6 |
| [L15](#l15-to-l19-after-month-2) | Mid/post-training (SFT/RLHF) | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) | after Month 2 |
| [L16](#l15-to-l19-after-month-2) | Post-training: RLVR | Tatsu | [slides](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf) | after Month 2 |
| [L17](#l15-to-l19-after-month-2) | Alignment: multimodality | Percy | [exec](https://cs336.stanford.edu/lectures/?trace=lecture_17) | after Month 2 |
| L18 | Guest lecture: Daniel Selsam | | video only | |
| L19 | Guest lecture: Dan Fu | | video only | |

## Summaries

### L01 Overview, tokenization

Why build language models from scratch, a short history from n-grams to open-weight
models, and the five course units (basics, systems, scaling, data, alignment). The second
half is tokenization: the `encode`/`decode` round trip, compression ratio in bytes per
token, and why character, byte and word tokenizers each fail (vocabulary size, sequence
length, unknown words). It ends with BPE trained on a small worked example, which is the
starting point for [0.1](../study-plan.md#01-byte-pair-encoding).

### L02 PyTorch (einops), resource accounting

Back-of-the-envelope accounting for time and memory. Covers float32, float16, bfloat16,
fp8 and fp4; einops for named-dimension tensor code; FLOPs versus FLOP/s and model FLOPs
utilization (MFU); arithmetic intensity and the roofline; why a training step costs about
6 × tokens × parameters FLOPs; optimizer state per parameter; and a minimal training loop
with gradient accumulation and activation checkpointing. This one lecture feeds most of
the accounting in weeks 2 and 3 ([2.7](../study-plan.md#27-model-size-versus-training-tokens),
[3.1](../study-plan.md#31-gpu-memory-hierarchy-and-arithmetic-intensity),
[3.3](../study-plan.md#33-memory-budget)).

### L03 Architectures, hyperparameters

A survey of what modern decoders actually use and why: pre-norm versus post-norm,
LayerNorm versus RMSNorm, gated activations such as SwiGLU, position encodings ending in
RoPE, and the usual hyperparameters (d_ff/d ratio, head dimension, depth versus width,
vocabulary size, weight decay). It also covers stability tricks for logits and attention,
such as z-loss and QK-norm. This is the lecture for all of
[week 1](../study-plan.md#week-1--modern-transformer-architecture).

### L04 Attention alternatives and mixture of experts

Ways to make attention cheaper than full softmax attention, and mixture-of-experts
layers that add parameters without adding FLOPs per token. Beyond this month's build, but
useful context for [1.5](../study-plan.md#15-grouped-query-attention) and for the
"what would you change next" part of the graduation report.

### L05 GPUs, TPUs

How accelerators are built: streaming multiprocessors, the memory hierarchy from
registers to HBM, why matmuls are fast and everything else is memory-bound, low precision
as a speed lever, and how tiling, fusion and recomputation make FlashAttention work.
Pairs with [3.1](../study-plan.md#31-gpu-memory-hierarchy-and-arithmetic-intensity) and
[3.6](../study-plan.md#36-memory-efficient-attention).

### L06 Kernels, Triton

GPU specs (A100, H100, B200) and the CUDA execution model; warps, occupancy, coalescing
and wave quantization; benchmarking with CUDA events and the PyTorch profiler; then
kernel fusion: a GeLU in plain PyTorch, `torch.compile` and Triton, followed by Triton
softmax, row-sum and matmul kernels. Pairs with [3.2](../study-plan.md#32-profiling) and
the tiling in [3.6](../study-plan.md#36-memory-efficient-attention).

### L07 Parallelism, part 1

Collective operations (broadcast, reduce, all-gather, reduce-scatter, all-reduce,
all-to-all), the interconnect hierarchy (NVLink, InfiniBand), `torch.distributed` and
NCCL, an all-reduce bandwidth benchmark, then data, tensor and pipeline parallelism
written out in code. The direct source for [3.4](../study-plan.md#34-data-parallelism-and-all-reduce)
and the two-process run in [E7](../build-plan.md#experiments).

### L08 Parallelism, part 2

The same strategies at scale: how real training runs combine data, tensor, pipeline,
sequence and expert parallelism, ZeRO/FSDP sharding, and how to choose a layout for a
given cluster. Study material for [3.5](../study-plan.md#35-tensor-and-pipeline-parallelism).

### L09 Scaling laws, part 1

Power laws in loss versus data, parameters and compute; how to fit them; and the
compute-optimal trade-off between model size and tokens (Kaplan versus Chinchilla). The
lecture behind [2.7](../study-plan.md#27-model-size-versus-training-tokens) and the
Chinchilla reading in week 3.

### L10 Inference

Inference as the dominant long-run cost; time-to-first-token, latency and throughput;
prefill versus generation and their arithmetic intensity; the KV cache and why batching
helps the MLPs but not attention; shrinking the cache with GQA, multi-head latent
attention, cross-layer and sliding-window attention; quantization; speculative sampling;
continuous batching and PagedAttention. Covers [1.5](../study-plan.md#15-grouped-query-attention),
[1.6](../study-plan.md#16-kv-caching) and [3.7](../study-plan.md#37-inference-batching-and-kv-cache-memory).

### L11 Scaling laws, part 2

Scaling in practice: case studies from published model reports, hyperparameter transfer
across scales (such as muP), and learning-rate schedules such as warmup-stable-decay that
make scaling experiments cheaper. Relevant to [2.2](../study-plan.md#22-learning-rate-schedules-and-warmup)
and [2.7](../study-plan.md#27-model-size-versus-training-tokens).

### L12 Evaluation

Perplexity, benchmarks and their pitfalls, and what an evaluation actually measures.
Read before writing the [M5 report](../build-plan.md#m5-graduation).

### L13 Data: sources, datasets

Where pretraining text comes from (Common Crawl, books, code, Wikipedia and more) and how
well-known datasets were assembled. Background for [2.6](../study-plan.md#26-data-quality).

### L14 Data: filtering, deduplication, mixing, synthetic data

Quality and language filters, exact and fuzzy (MinHash) deduplication, mixing data
sources, and synthetic data. The methods you would use to build the two datasets in
[2.6](../study-plan.md#26-data-quality) and experiment E8.

### L15 to L19 after Month 2

Post-training (SFT, RLHF, RL with verifiable rewards), multimodality and two guest
lectures. They go with Assignment 5 and are outside this month's plan.
