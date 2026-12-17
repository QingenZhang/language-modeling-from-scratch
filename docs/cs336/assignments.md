# CS336 assignments

Back to the [course map](README.md). Each assignment is a GitHub repo with a handout PDF,
a skeleton package and a test suite. Tests call your code through `tests/adapters.py`,
so you connect your own implementation there and run `uv run pytest`.

| | Topic | Repo | Handout | This plan |
| --- | --- | --- | --- | --- |
| [A1](#a1-basics) | Basics: BPE tokenizer, Transformer LM, AdamW, training loop, train on TinyStories and OpenWebText | [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) | [PDF](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf) | weeks 0–2 |
| [A2](#a2-systems) | Systems: profiling, benchmarking, Triton FlashAttention-2, distributed data parallel, optimizer sharding | [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems) | [PDF](https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf) | week 3 |
| A3 | Scaling: fit a scaling law under a compute budget using a training API | [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) | [PDF](https://github.com/stanford-cs336/assignment3-scaling/blob/main/cs336_assignment3_scaling.pdf) | after Month 2 (relates to 2.7) |
| A4 | Data: turn Common Crawl into pretraining data; filtering and deduplication | [assignment4-data](https://github.com/stanford-cs336/assignment4-data) | [PDF](https://github.com/stanford-cs336/assignment4-data/blob/main/cs336_assignment4_data.pdf) | after Month 2 (relates to 2.6) |
| A5 | Alignment and reasoning RL: SFT and RL for math reasoning; optional DPO safety part | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment) | [PDF](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2026_assignment5_alignment.pdf) · [optional part 2](https://github.com/stanford-cs336/assignment5-alignment/blob/main/cs336_spring2025_assignment5_supplement_safety_rlhf.pdf) | after Month 2 |

A3 is built around a hosted training API for enrolled students; its README describes how
non-students can train locally instead, after downloading tokenized data.

## A1 Basics

Handout version 26.0.3 (Spring 2026). Section numbers and problem names below come from
that version; point values in brackets. The data (TinyStories and an OpenWebText sample)
is downloaded as the repo README describes. The repo is a submodule at
`third_party/cs336-assignment1-basics`, and its tests run against our modules; see
[using the assignments](README.md#using-the-assignments-here).

| Handout section | Problems | Plan |
| --- | --- | --- |
| §2.1–2.2 Unicode and its encodings | `unicode1` [1], `unicode2` [3] | [0.1](../study-plan.md#01-byte-pair-encoding) |
| §2.3–2.5 Subword tokenization, BPE training | `train_bpe` [15], `train_bpe_tinystories` [2], `train_bpe_expts_owt` [2] | [0.1](../study-plan.md#01-byte-pair-encoding) |
| §2.6–2.7 Encoding, decoding, experiments | `tokenizer` [15], `tokenizer_experiments` [4] | [0.1](../study-plan.md#01-byte-pair-encoding) |
| §3.1–3.2 Transformer LM overview, einsum and batching | | [1.7](../study-plan.md#17-decoder-only-transformer) |
| §3.3 Linear and Embedding modules, initialization | `linear` [1], `embedding` [1] | [0.2](../study-plan.md#02-embeddings-and-weight-tying) |
| §3.4.1 RMSNorm | `rmsnorm` [1] | [1.2](../study-plan.md#12-rmsnorm) |
| §3.4.2 Position-wise feed-forward (SwiGLU) | `positionwise_feedforward` [2] | [1.4](../study-plan.md#14-swiglu) |
| §3.4.3 Relative positional embeddings (RoPE) | `rope` [2] | [1.3](../study-plan.md#13-rotary-positional-embeddings) |
| §3.4.4 Scaled dot-product attention | `softmax` [1], `scaled_dot_product_attention` [5] | [0.4](../study-plan.md#04-scaled-dot-product-attention) |
| §3.4.5 Causal multi-head self-attention | `multihead_self_attention` [5] | [0.5](../study-plan.md#05-multi-head-attention), [0.6](../study-plan.md#06-causal-masking) |
| §3.4 Pre-norm block, §3.5 full LM | `transformer_block` [3], `transformer_lm` [3], `transformer_accounting` [5] | [1.1](../study-plan.md#11-residual-connections-and-pre-norm), [1.7](../study-plan.md#17-decoder-only-transformer), [2.7](../study-plan.md#27-model-size-versus-training-tokens) |
| §4.1 Cross-entropy | `cross_entropy` [1] | [2.1](../study-plan.md#21-training-loop-and-data-pipeline) |
| §4.2 SGD | `learning_rate_tuning` [1] | [2.2](../study-plan.md#22-learning-rate-schedules-and-warmup) |
| §4.3 AdamW | `adamw` [2], `adamw_accounting` [2] | [2.1](../study-plan.md#21-training-loop-and-data-pipeline), [3.3](../study-plan.md#33-memory-budget) |
| §4.4 Learning-rate scheduling | `learning_rate_schedule` [1] | [2.2](../study-plan.md#22-learning-rate-schedules-and-warmup) |
| §4.5 Gradient clipping | `gradient_clipping` [1] | [2.5](../study-plan.md#25-gradient-clipping-and-instability) |
| §5 Data loader, checkpointing, training loop | `data_loading` [2], `checkpointing` [1], `training_together` [4] | [2.1](../study-plan.md#21-training-loop-and-data-pipeline) |
| §6 Generating text | `decoding` [3] | [1.6](../study-plan.md#16-kv-caching), [3.7](../study-plan.md#37-inference-batching-and-kv-cache-memory) |
| §7.1–7.2 Experiments on TinyStories | `experiment_log` [3], `learning_rate` [3], `batch_size_experiment` [1], `generate` [1] | [2.2](../study-plan.md#22-learning-rate-schedules-and-warmup), [2.3](../study-plan.md#23-batch-size-and-gradient-accumulation), [M3](../build-plan.md#m3-trained-model-end-of-week-2) |
| §7.3 Ablations | `layer_norm_ablation` [1], `pre_norm_ablation` [1], `no_pos_emb` [1], `swiglu_ablation` [1] | [1.1](../study-plan.md#11-residual-connections-and-pre-norm)–[1.4](../study-plan.md#14-swiglu), [E2](../build-plan.md#experiments) |
| §7.4–7.5 OpenWebText, own modification and leaderboard | `main_experiment` [2] | [M5](../build-plan.md#m5-graduation) |

**Where this plan differs from A1.** The plan adds weight tying (0.2), absolute
positional encodings (0.3), GQA (1.5), KV caching (1.6) and mixed precision (2.4), none of
which A1 asks for. A1's `layer_norm_ablation` removes RMSNorm entirely, while this plan's
[E2](../build-plan.md#experiments) compares RMSNorm with LayerNorm. A1 has a
from-scratch rule similar to this repo's [ground rules](../build-plan.md#ground-rules);
check the handout's overview for its exact list of allowed `torch` features.

## A2 Systems

Problem names below follow the Spring 2025 handout (version 1.0.4); the 2026 handout is
in the repo and may renumber or rename parts. The repo ships a staff solution to A1 in
`cs336-basics/` that you can replace with your own model.

| Part | Problems | Plan |
| --- | --- | --- |
| Profiling and benchmarking: model sizing, end-to-end timing, Nsight Systems | `benchmarking_script`, `nsys_profile` | [3.2](../study-plan.md#32-profiling) |
| Mixed precision | `mixed_precision_accumulation`, `benchmarking_mixed_precision` | [2.4](../study-plan.md#24-mixed-precision) |
| Memory profiling | `memory_profiling` | [3.3](../study-plan.md#33-memory-budget) |
| Attention: PyTorch baseline, `torch.compile`, FlashAttention-2 in Triton | `pytorch_attention`, `torch_compile`, `flash_forward`, `flash_backward`, `flash_benchmarking` | [3.6](../study-plan.md#36-memory-efficient-attention) |
| Single-node communication | `distributed_communication_single_node` | [3.4](../study-plan.md#34-data-parallelism-and-all-reduce) |
| Distributed data parallel: naive, flattened, overlapped, bucketed | `naive_ddp`, `naive_ddp_benchmarking`, `minimal_ddp_flat_benchmarking`, `ddp_overlap_individual_parameters`, `ddp_overlap_bucketed` (+ benchmarking) | [3.4](../study-plan.md#34-data-parallelism-and-all-reduce), [E7](../build-plan.md#experiments) |
| 4D parallelism | `communication_accounting` | [3.5](../study-plan.md#35-tensor-and-pipeline-parallelism) |
| Optimizer state sharding | `optimizer_state_sharding`, `optimizer_state_sharding_accounting` | [3.3](../study-plan.md#33-memory-budget) |

Triton and NCCL parts need an NVIDIA GPU. The DDP parts can be prototyped on CPU with
the `gloo` backend, as the [build plan](../build-plan.md#hardware) suggests for E7.
