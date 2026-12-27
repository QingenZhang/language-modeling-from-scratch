# Language Modeling from Scratch

A GPT-style language model built from first principles in PyTorch: tokenizer, attention,
a LLaMA-style decoder, a training loop and the systems tools to measure it. The work
follows [Stanford CS336](https://cs336.stanford.edu/) over four weeks and ends with a
trained 10–30M-parameter model and an experimentally supported argument about one
architectural choice.

| Read | For |
| --- | --- |
| [Study plan](docs/study-plan.md) | Concepts, readings, derivations and the questions to answer, weeks 0–3 |
| [Build plan](docs/build-plan.md) | Build order (CS336 handout order plus this repo's add-ons), modules, tests, experiments and milestones |
| [Component map](#component-map) | Where each component's note, code, tests and experiment live, and its status |
| [CS336 course map](docs/cs336/README.md) | Every CS336 lecture, video and assignment problem, mapped to plan sections |
| [Experiments](experiments/README.md) | Protocol and index of results |

**Status:** CS336 Assignment 1 is done: BPE tokenizer, a LLaMA-style 22.7M-parameter decoder trained
on TinyStories to validation loss 1.335, and the handout's sweeps, ablations and OpenWebText runs
([results](experiments/README.md#cs336-assignment-1-experiments)). Next: this plan's add-ons (E1–E4,
GQA, KV cache), then Assignment 2.

The CS336 assignments set the build order and their test suites are the spec. This
repository adds its own tests, notes, experiments E1–E8 and the final report on top.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run from the
repository root. The project pins Python 3.12 and uses CPU PyTorch on Linux and Windows.
No GPU, account or dataset download is needed.

```sh
uv sync --locked
uv run --locked python -m lm_scratch.baselines.bigram   # the baseline demo
uv run --locked pytest -q                                # tests
uv run --locked ruff check . && uv run --locked ruff format --check .
```

CS336 Assignment 1's own test suite also runs against this code; see
[CS336 course map · using the assignments](docs/cs336/README.md#using-the-assignments-here).
It is a git submodule pointing at a private copy of Stanford's A1 repo; run
`sh scripts/cs336_a1/fetch_a1.sh` to fetch it, which falls back to Stanford's public
repository if you can't read the private one.

## How this repository is organized

```text
docs/
  study-plan.md      what to understand, by week and component number
  build-plan.md      what to build and measure, same numbering
  notes/<slug>.md    one concept note per component: problem, property, experiment
  papers/            one-page reading notes
  cs336/             index of CS336 lectures and assignments, mapped to plan sections
src/lm_scratch/
  baselines/  tokenizer/  model/  training/  systems/
tests/               mirrors src/: tests/<area>/test_<file>.py
experiments/
  eNN-<slug>/        README (question → conclusion), configs, results/
scripts/cs336_a1/    runs CS336 Assignment 1's tests against our modules
third_party/         CS336 Assignment 1 as a pinned git submodule (MIT)
```

Every component lives in four places: a **concept note**, **code**, **tests** and,
sometimes, an **experiment**. Three conventions keep them one click apart:

1. **One number, two plans.** Component 0.4 has a section with the same heading, and so
   the same anchor, in both plans. From any study section you can jump straight to its
   build section by changing the file name.
2. **One slug everywhere.** The slug (for example `rope`) names the note
   `docs/notes/rope.md`, usually the code file `src/lm_scratch/model/rope.py` and its
   test `tests/model/test_rope.py`. Each note opens with links to its plans, code, tests
   and experiments, and each module's docstring links back to its note.
3. **One hub.** The component map below is the index. When a file lands, turn its path
   into a link and update the status.

Claims go in notes, evidence goes in experiments, and each claim links its evidence.

## Component map

⬜ planned · 🟨 in progress · ✅ done. Note = `docs/notes/<slug>.md`; code is under
`src/lm_scratch/`, tests under `tests/` with the same subfolder.

Components built for CS336 Assignment 1 link to that code, which lives in a separate, private
repository for now; ✅ means the A1 tests pass. 🟨 means the A1 part is done but this plan's add-on
(an experiment E1–E8 or an extra variant) is not. Results of the A1 training runs are in the
[experiment index](experiments/README.md#cs336-assignment-1-experiments).

| # | Component | Plans | Note | Code | Exp. | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 0.1 | Byte-pair encoding | [study](docs/study-plan.md#01-byte-pair-encoding) · [build](docs/build-plan.md#01-byte-pair-encoding) | [`bpe`](docs/notes/bpe.md) | [A1 `bpe.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/bpe.py) |  | ✅ |
| 0.2 | Embeddings and weight tying | [study](docs/study-plan.md#02-embeddings-and-weight-tying) · [build](docs/build-plan.md#02-embeddings-and-weight-tying) | [`embedding`](docs/notes/embedding.md) | [A1 `Embedding`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L28) | [tying](experiments/a1-weight-tying/README.md) | ✅ |
| 0.3 | Positional encoding | [study](docs/study-plan.md#03-positional-encoding) · [build](docs/build-plan.md#03-positional-encoding) | [`positional`](docs/notes/positional.md) | RoPE only (see 1.3) | [NoPE](experiments/a1-ablations/README.md) | 🟨 |
| 0.4 | Scaled dot-product attention | [study](docs/study-plan.md#04-scaled-dot-product-attention) · [build](docs/build-plan.md#04-scaled-dot-product-attention) | `attention` | [A1 `scaled_dot_product_attention`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L125) | E1 | 🟨 |
| 0.5 | Multi-head attention | [study](docs/study-plan.md#05-multi-head-attention) · [build](docs/build-plan.md#05-multi-head-attention) | `multi-head-attention` | [A1 `MultiHeadSelfAttention`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L142) |  | ✅ |
| 0.6 | Causal masking | [study](docs/study-plan.md#06-causal-masking) · [build](docs/build-plan.md#06-causal-masking) | `causal-mask` | [A1 `MultiHeadSelfAttention`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L142) |  | ✅ |
| 1.1 | Residual connections and pre-norm | [study](docs/study-plan.md#11-residual-connections-and-pre-norm) · [build](docs/build-plan.md#11-residual-connections-and-pre-norm) | [`pre-norm`](docs/notes/pre-norm.md) | [A1 `TransformerBlock`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L206) | [post-norm](experiments/a1-ablations/README.md) | ✅ |
| 1.2 | RMSNorm | [study](docs/study-plan.md#12-rmsnorm) · [build](docs/build-plan.md#12-rmsnorm) | [`rmsnorm`](docs/notes/rmsnorm.md) | [A1 `RMSNorm`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L46) | E2 · [no norm](experiments/a1-ablations/README.md) | 🟨 |
| 1.3 | Rotary positional embeddings | [study](docs/study-plan.md#13-rotary-positional-embeddings) · [build](docs/build-plan.md#13-rotary-positional-embeddings) | [`rope`](docs/notes/rope.md) | [A1 `RotaryPositionalEmbedding`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L93) | [NoPE](experiments/a1-ablations/README.md) | ✅ |
| 1.4 | SwiGLU | [study](docs/study-plan.md#14-swiglu) · [build](docs/build-plan.md#14-swiglu) | [`swiglu`](docs/notes/swiglu.md) | [A1 `SwiGLU`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L72) | [SiLU](experiments/a1-ablations/README.md) | ✅ |
| 1.5 | Grouped-query attention | [study](docs/study-plan.md#15-grouped-query-attention) · [build](docs/build-plan.md#15-grouped-query-attention) | `gqa` | `model/attention.py` |  | ⬜ |
| 1.6 | KV caching | [study](docs/study-plan.md#16-kv-caching) · [build](docs/build-plan.md#16-kv-caching) | `kv-cache` | `model/kv_cache.py` | E5 | ⬜ |
| 1.7 | Decoder-only transformer | [study](docs/study-plan.md#17-decoder-only-transformer) · [build](docs/build-plan.md#17-decoder-only-transformer) | [`transformer`](docs/notes/transformer.md) | [A1 `TransformerLM`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/model.py#L250) | [OWT](experiments/a1-owt/README.md) | ✅ |
| 2.1 | Training loop and data pipeline | [study](docs/study-plan.md#21-training-loop-and-data-pipeline) · [build](docs/build-plan.md#21-training-loop-and-data-pipeline) | `training-loop` | [A1 `train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) |  | ✅ |
| 2.2 | Learning-rate schedules and warmup | [study](docs/study-plan.md#22-learning-rate-schedules-and-warmup) · [build](docs/build-plan.md#22-learning-rate-schedules-and-warmup) | [`lr-schedule`](docs/notes/lr-schedule.md) | [A1 `get_lr_cosine_schedule`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/training.py#L97) | E3 · [LR sweep](experiments/a1-lr-sweep/README.md) | 🟨 |
| 2.3 | Batch size and gradient accumulation | [study](docs/study-plan.md#23-batch-size-and-gradient-accumulation) · [build](docs/build-plan.md#23-batch-size-and-gradient-accumulation) | [`grad-accum`](docs/notes/grad-accum.md) | [A1 `train.py`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) | [batch](experiments/a1-batch-size/README.md) | 🟨 |
| 2.4 | Mixed precision | [study](docs/study-plan.md#24-mixed-precision) · [build](docs/build-plan.md#24-mixed-precision) | [`mixed-precision`](docs/notes/mixed-precision.md) | [A1 `train.py --bf16`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/train.py) | [bf16 edge](experiments/a1-lr-sweep/README.md) | 🟨 |
| 2.5 | Gradient clipping and instability | [study](docs/study-plan.md#25-gradient-clipping-and-instability) · [build](docs/build-plan.md#25-gradient-clipping-and-instability) | `grad-clip` | [A1 `clip_gradients`](https://github.com/QingenZhang/cs336-assignment1-basics/blob/b97bf017df8f7e10a5a1b0d940794b3fb2ae1cda/cs336_basics/training.py#L113) | [LR edge](experiments/a1-lr-sweep/README.md) | ✅ |
| 2.6 | Data quality | [study](docs/study-plan.md#26-data-quality) · [build](docs/build-plan.md#26-data-quality) | `data-quality` | `training/data.py` | E8 | ⬜ |
| 2.7 | Model size versus training tokens | [study](docs/study-plan.md#27-model-size-versus-training-tokens) · [build](docs/build-plan.md#27-model-size-versus-training-tokens) | `scaling` | `systems/accounting.py` | E4 | ⬜ |
| 3.1 | GPU memory hierarchy and arithmetic intensity | [study](docs/study-plan.md#31-gpu-memory-hierarchy-and-arithmetic-intensity) · [build](docs/build-plan.md#31-gpu-memory-hierarchy-and-arithmetic-intensity) | `arithmetic-intensity` | `—` |  | ⬜ |
| 3.2 | Profiling | [study](docs/study-plan.md#32-profiling) · [build](docs/build-plan.md#32-profiling) | `profiling` | `systems/profile.py` |  | ⬜ |
| 3.3 | Memory budget | [study](docs/study-plan.md#33-memory-budget) · [build](docs/build-plan.md#33-memory-budget) | `memory-budget` | `systems/accounting.py` | E6 | ⬜ |
| 3.4 | Data parallelism and all-reduce | [study](docs/study-plan.md#34-data-parallelism-and-all-reduce) · [build](docs/build-plan.md#34-data-parallelism-and-all-reduce) | `ddp` | `systems/ddp.py` | E7 | ⬜ |
| 3.5 | Tensor and pipeline parallelism | [study](docs/study-plan.md#35-tensor-and-pipeline-parallelism) · [build](docs/build-plan.md#35-tensor-and-pipeline-parallelism) | `model-parallelism` | `—` |  | ⬜ |
| 3.6 | Memory-efficient attention | [study](docs/study-plan.md#36-memory-efficient-attention) · [build](docs/build-plan.md#36-memory-efficient-attention) | `flash-attention` | `model/attention.py` |  | ⬜ |
| 3.7 | Inference batching and KV-cache memory | [study](docs/study-plan.md#37-inference-batching-and-kv-cache-memory) · [build](docs/build-plan.md#37-inference-batching-and-kv-cache-memory) | `inference` | `systems/bench_inference.py` | E5 | ⬜ |

## Milestones

| Milestone | Due | Status |
| --- | --- | --- |
| M0 Foundation: layout, CI, bigram baseline | done | ✅ |
| [M1 Representation](docs/build-plan.md#m1-representation-end-of-week-0): BPE, attention, E1 | end of week 0 | 🟨 E1 open |
| [M2 Architecture](docs/build-plan.md#m2-architecture-end-of-week-1): `TransformerLM`, parameter count, KV cache | end of week 1 | 🟨 KV cache open |
| [M3 Trained model](docs/build-plan.md#m3-trained-model-end-of-week-2): 10–30M model, ablations E2–E4 | end of week 2 | 🟨 model trained; E2–E4 open |
| [M4 Systems](docs/build-plan.md#m4-systems-end-of-week-3): profiler, memory budget, DDP, inference E5–E7 | end of week 3 | ⬜ |
| [M5 Graduation](docs/build-plan.md#m5-graduation): `docs/report.md` | end of month | ⬜ |

## Development

Keep implementation in `src/lm_scratch/`, small deterministic tests in `tests/` and
experiment write-ups in `experiments/`. Keep datasets (`data/`), runs (`runs/`) and
checkpoints local; they are ignored by Git. CI runs lint, format and tests on every
push and pull request.

This is an independent study project. If you take CS336 for credit, follow the course
rules on AI assistance and submissions.

## License

[MIT](LICENSE). The CS336 Assignment 1 submodule under `third_party/` keeps its own MIT license.
