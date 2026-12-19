# CS336 course map

[Stanford CS336: Language Modeling from Scratch](https://cs336.stanford.edu/) (Spring 2026,
Tatsunori Hashimoto and Percy Liang) is the backbone of this repository's
[study plan](../study-plan.md) and [build plan](../build-plan.md). This folder is a
navigable index of the course: where each lecture, video and assignment lives, a short
summary of each, and which plan section it serves.

| Read | For |
| --- | --- |
| [Plan section → course material](#plan-section--course-material) | Below: for each component 0.1–3.7, the lecture and assignment problem to use |
| [Lectures](lectures.md) | All 19 lectures: format, link, summary, plan sections |
| [Assignments](assignments.md) | A1–A5: repos, handouts, and A1/A2 problems mapped to plan sections |

Everything here is a link or our own summary. The one piece of course code is
Assignment 1, included as a pinned git submodule (MIT, Troy's private copy of Stanford's
repo, with a public fallback) so its tests can check our
modules; see [using the assignments](#using-the-assignments-here) and [licensing](#licensing).

## Where things are

| Material | Where | Notes |
| --- | --- | --- |
| Course site and schedule | [cs336.stanford.edu](https://cs336.stanford.edu/) | Dates, lecturers, assignment deadlines |
| Executable lectures (01, 02, 06, 07, 10, 12, 13, 14, 17) | `https://cs336.stanford.edu/lectures/?trace=lecture_NN` | Percy's lectures are Python programs you step through in the browser; links in [lectures.md](lectures.md) |
| Slide lectures (03, 04, 05, 08, 09, 11, 15, 16) | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) as `lecture_NN.pdf` | Tatsu's lectures |
| Lecture source code | [stanford-cs336/lectures](https://github.com/stanford-cs336/lectures) | `lecture_NN.py`; the repo README explains how to render them locally |
| Videos | [YouTube playlist, Spring 2026](https://www.youtube.com/watch?v=JuoVZkPBiKk&list=PLoROMvodv4rMqXOcazWaTUHhq-yembLCV) | One video per lecture, in schedule order |
| Assignments | [github.com/stanford-cs336](https://github.com/stanford-cs336) | Each repo has the handout PDF, a test suite and `tests/adapters.py`; see [assignments.md](assignments.md) |
| Earlier offerings | [Spring 2025](https://cs336.stanford.edu/spring2025/) · [Spring 2024](https://cs336.stanford.edu/spring2024/) | Useful second explanations of the same topics |
| AI-use policy | [Course AI policy](https://docs.google.com/document/d/1SZAlExB1qAc9izHt54gwunNpjKE6wXb8Y7yA_e-baK8) | Binding only if you take the course for credit |
| GPU rental for self-study | [Modal](https://modal.com/pricing) · [Lambda](https://lambda.ai/pricing) · [RunPod](https://www.runpod.io/pricing) · [Nebius](https://nebius.com/prices) · [Together](https://www.together.ai/pricing#gpu-clusters) | Listed by the course; see [build plan · Hardware](../build-plan.md#hardware) |

The 2026 course page lists no separate reading list. The papers for each week are in the
[study plan](../study-plan.md) and the lectures cite their own sources.

## Plan section → course material

"A1 §3.4.1 `rmsnorm`" means section 3.4.1 of the
[Assignment 1 handout](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)
(numbering from version 26.0.3), problem `rmsnorm`. A2 problems are named as in the
[Assignment 2 handout](https://github.com/stanford-cs336/assignment2-systems/blob/main/cs336_assignment2_systems.pdf).
Lecture links go to [lectures.md](lectures.md), which links on to the slides and videos.

| # | Component | Lectures | Assignment |
| --- | --- | --- | --- |
| 0.1 | [Byte-pair encoding](../study-plan.md#01-byte-pair-encoding) | [L01](lectures.md#l01-overview-tokenization) | A1 §2 `unicode1`, `unicode2`, `train_bpe`, `tokenizer`, `tokenizer_experiments` |
| 0.2 | [Embeddings and weight tying](../study-plan.md#02-embeddings-and-weight-tying) | [L02](lectures.md#l02-pytorch-einops-resource-accounting) (parameter counting), [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.3 `linear`, `embedding`. A1 uses an untied LM head; tying is this repo's addition |
| 0.3 | [Positional encoding](../study-plan.md#03-positional-encoding) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §7.3 `no_pos_emb` (ablation) |
| 0.4 | [Scaled dot-product attention](../study-plan.md#04-scaled-dot-product-attention) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4.4 `softmax`, `scaled_dot_product_attention` |
| 0.5 | [Multi-head attention](../study-plan.md#05-multi-head-attention) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4.5 `multihead_self_attention` |
| 0.6 | [Causal masking](../study-plan.md#06-causal-masking) | | A1 §3.4.5 `multihead_self_attention` |
| 1.1 | [Residual connections and pre-norm](../study-plan.md#11-residual-connections-and-pre-norm) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4 `transformer_block`; §7.3 `pre_norm_ablation` |
| 1.2 | [RMSNorm](../study-plan.md#12-rmsnorm) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4.1 `rmsnorm`; §7.3 `layer_norm_ablation` (removes the norm, unlike our E2) |
| 1.3 | [Rotary positional embeddings](../study-plan.md#13-rotary-positional-embeddings) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4.3 `rope` |
| 1.4 | [SwiGLU](../study-plan.md#14-swiglu) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.4.2 `positionwise_feedforward`; §7.3 `swiglu_ablation` |
| 1.5 | [Grouped-query attention](../study-plan.md#15-grouped-query-attention) | [L10](lectures.md#l10-inference) (shrinking the KV cache), [L04](lectures.md#l04-attention-alternatives-and-mixture-of-experts) | Not in A1 |
| 1.6 | [KV caching](../study-plan.md#16-kv-caching) | [L10](lectures.md#l10-inference) | Not in A1; A1 §6 `decoding` is the uncached baseline |
| 1.7 | [Decoder-only transformer](../study-plan.md#17-decoder-only-transformer) | [L03](lectures.md#l03-architectures-hyperparameters) | A1 §3.1, §3.5 `transformer_lm`, `transformer_accounting` |
| 2.1 | [Training loop and data pipeline](../study-plan.md#21-training-loop-and-data-pipeline) | [L02](lectures.md#l02-pytorch-einops-resource-accounting) | A1 §4.1–4.3 `cross_entropy`, `adamw`; §5 `data_loading`, `checkpointing`, `training_together` |
| 2.2 | [Learning-rate schedules and warmup](../study-plan.md#22-learning-rate-schedules-and-warmup) | [L03](lectures.md#l03-architectures-hyperparameters), [L11](lectures.md#l11-scaling-laws-part-2) | A1 §4.4 `learning_rate_schedule`; §4.2 `learning_rate_tuning`; §7.2 `learning_rate` |
| 2.3 | [Batch size and gradient accumulation](../study-plan.md#23-batch-size-and-gradient-accumulation) | [L02](lectures.md#l02-pytorch-einops-resource-accounting) | A1 §7.2 `batch_size_experiment` |
| 2.4 | [Mixed precision](../study-plan.md#24-mixed-precision) | [L02](lectures.md#l02-pytorch-einops-resource-accounting), [L05](lectures.md#l05-gpus-tpus) | A2 `mixed_precision_accumulation`, `benchmarking_mixed_precision` |
| 2.5 | [Gradient clipping and instability](../study-plan.md#25-gradient-clipping-and-instability) | [L03](lectures.md#l03-architectures-hyperparameters) (stability tricks) | A1 §4.5 `gradient_clipping`; §7.2.3 debugging tips |
| 2.6 | [Data quality](../study-plan.md#26-data-quality) | [L13](lectures.md#l13-data-sources-datasets), [L14](lectures.md#l14-data-filtering-deduplication-mixing-synthetic-data) | A4 (after Month 2) |
| 2.7 | [Model size versus training tokens](../study-plan.md#27-model-size-versus-training-tokens) | [L09](lectures.md#l09-scaling-laws-part-1), [L11](lectures.md#l11-scaling-laws-part-2), [L02](lectures.md#l02-pytorch-einops-resource-accounting) (6ND) | A1 `transformer_accounting`, `adamw_accounting`; A3 (after Month 2) |
| 3.1 | [GPU memory hierarchy and arithmetic intensity](../study-plan.md#31-gpu-memory-hierarchy-and-arithmetic-intensity) | [L05](lectures.md#l05-gpus-tpus), [L02](lectures.md#l02-pytorch-einops-resource-accounting) (roofline), [L06](lectures.md#l06-kernels-triton) | |
| 3.2 | [Profiling](../study-plan.md#32-profiling) | [L06](lectures.md#l06-kernels-triton) | A2 §1.1 `benchmarking_script`, `nsys_profile` |
| 3.3 | [Memory budget](../study-plan.md#33-memory-budget) | [L02](lectures.md#l02-pytorch-einops-resource-accounting) | A1 `adamw_accounting`; A2 `memory_profiling` |
| 3.4 | [Data parallelism and all-reduce](../study-plan.md#34-data-parallelism-and-all-reduce) | [L07](lectures.md#l07-parallelism-part-1) | A2 §2 `distributed_communication_single_node`, `naive_ddp`, `ddp_overlap_*` |
| 3.5 | [Tensor and pipeline parallelism](../study-plan.md#35-tensor-and-pipeline-parallelism) | [L07](lectures.md#l07-parallelism-part-1), [L08](lectures.md#l08-parallelism-part-2) | A2 `communication_accounting` |
| 3.6 | [Memory-efficient attention](../study-plan.md#36-memory-efficient-attention) | [L05](lectures.md#l05-gpus-tpus), [L06](lectures.md#l06-kernels-triton) | A2 §1.2–1.3 `pytorch_attention`, `flash_forward`, `flash_backward` |
| 3.7 | [Inference batching and KV-cache memory](../study-plan.md#37-inference-batching-and-kv-cache-memory) | [L10](lectures.md#l10-inference) | A1 §6 `decoding` |

## Using the assignments here

Our modules follow the plan's own names and tests, not A1's, but the A1 handout is the
precise specification for most of weeks 0–2. Use it two ways:

- **As a specification.** Read the handout section listed above before writing the
  test for a component.
- **As an external check.** A1's repo is a git submodule at
  [`third_party/cs336-assignment1-basics`](../../third_party/), pinned to a fixed commit.
  The submodule points at
  [QingenZhang/cs336-assignment1-basics](https://github.com/QingenZhang/cs336-assignment1-basics),
  a private copy of
  [stanford-cs336/assignment1-basics](https://github.com/stanford-cs336/assignment1-basics)
  (its `upstream` remote).
  Its test suite calls student code through `tests/adapters.py`;
  [`scripts/cs336_a1/adapters.py`](../../scripts/cs336_a1/adapters.py) is our version,
  which points those calls at `lm_scratch`. Tests whose adapter is not connected yet
  are skipped, so the suite turns into real checks one component at a time. CI runs
  it as the `cs336-a1` job.

```sh
sh scripts/cs336_a1/fetch_a1.sh
uv run --locked --with einops --with jaxtyping --with psutil --with tiktoken \
    python scripts/cs336_a1/run_tests.py -k rmsnorm     # any pytest arguments
```

When a component lands, override its adapter in `scripts/cs336_a1/adapters.py` (the
file's docstring has an example) and its A1 tests start running. To move to a newer A1, first bring the private copy up to date with Stanford's
(`git fetch upstream && git merge upstream/main` there, then push), then run
`git -C third_party/cs336-assignment1-basics pull` here and commit the new pointer.

**Without access to the private copy.** `fetch_a1.sh` tries the private repository
first and, if it can't read it, clones Stanford's public one instead: at the pinned
commit when Stanford has it, otherwise at Stanford's `main`. A plain
`git clone --recurse-submodules` fails on the submodule for anyone but Troy, so use
the script.

**CI setup.** The `cs336-a1` job reads the private copy with a repository secret named
`CS336_A1_TOKEN`. To create it: on GitHub, Settings → Developer settings → Personal
access tokens → Fine-grained tokens → Generate new token; Repository access: Only
select repositories → `cs336-assignment1-basics`; Permissions: Contents → Read-only.
Then in this repository, Settings → Secrets and variables → Actions → New repository
secret, name `CS336_A1_TOKEN`, value the token. Fine-grained tokens expire; renew the
secret when it does. Without the secret (or on pull requests from forks, which never
get secrets) the job falls back to Stanford's repository and leaves a warning in the
run summary. With a secret that doesn't work, the job fails.
The tokenizer tests download the GPT-2 vocabulary through `tiktoken` on first use.

## Licensing

- The [lectures repo](https://github.com/stanford-cs336/lectures) shows no license, so
  slides, lecture code and videos are linked, never copied.
- The assignment repos are MIT licensed (copyright Stanford University). Assignment 1
  is a git submodule, so its code and license stay in its own repository and are
  referenced, not copied. Handouts are linked, and the summaries here are our own.
- If you take CS336 for credit, follow the course's honor code and AI policy; this
  repository is independent study.

*Inventoried from cs336.stanford.edu and github.com/stanford-cs336 on 2026-12-17.
Summaries of the PDF lectures (03, 04, 05, 08, 09, 11, 15, 16) are based on their titles
and the Spring 2025 versions of the same lectures; check the slides.*
