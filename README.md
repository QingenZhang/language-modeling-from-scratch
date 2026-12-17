# Language Modeling from Scratch

A GPT-style language model built from first principles in PyTorch: tokenizer, attention,
a LLaMA-style decoder, a training loop and the systems tools to measure it. The work
follows [Stanford CS336](https://cs336.stanford.edu/) over four weeks and ends with a
trained 10–30M-parameter model and an experimentally supported argument about one
architectural choice.

| Read | For |
| --- | --- |
| [Study plan](docs/study-plan.md) | Concepts, readings, derivations and the questions to answer, weeks 5–8 |
| [Build plan](docs/build-plan.md) | Modules, tests, experiments and milestones, weeks 5–8 |
| [Component map](#component-map) | Where each component's note, code, tests and experiment live, and its status |
| [Experiments](experiments/README.md) | Protocol and index of results |

**Status:** M0 Foundation is done (layout, CI and a [byte bigram baseline](docs/notes/bigram.md)).
Next: [M1 Representation](docs/build-plan.md#m1-representation-end-of-week-5).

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

## How this repository is organized

```text
docs/
  study-plan.md      what to understand, by week and component number
  build-plan.md      what to build and measure, same numbering
  notes/<slug>.md    one concept note per component: problem, property, experiment
  papers/            one-page reading notes
src/lm_scratch/
  baselines/  tokenizer/  model/  training/  systems/
tests/               mirrors src/: tests/<area>/test_<file>.py
experiments/
  eNN-<slug>/        README (question → conclusion), configs, results/
```

Every component lives in four places: a **concept note**, **code**, **tests** and,
sometimes, an **experiment**. Three conventions keep them one click apart:

1. **One number, two plans.** Component 5.4 has a section with the same heading, and so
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

| # | Component | Plans | Note | Code | Exp. | Status |
| --- | --- | --- | --- | --- | --- | --- |
| 5.1 | Byte-pair encoding | [study](docs/study-plan.md#51-byte-pair-encoding) · [build](docs/build-plan.md#51-byte-pair-encoding) | `bpe` | `tokenizer/bpe.py` |  | ⬜ |
| 5.2 | Embeddings and weight tying | [study](docs/study-plan.md#52-embeddings-and-weight-tying) · [build](docs/build-plan.md#52-embeddings-and-weight-tying) | `embedding` | `model/layers.py` |  | ⬜ |
| 5.3 | Positional encoding | [study](docs/study-plan.md#53-positional-encoding) · [build](docs/build-plan.md#53-positional-encoding) | `positional` | `model/positional.py` |  | ⬜ |
| 5.4 | Scaled dot-product attention | [study](docs/study-plan.md#54-scaled-dot-product-attention) · [build](docs/build-plan.md#54-scaled-dot-product-attention) | `attention` | `model/attention.py` | E1 | ⬜ |
| 5.5 | Multi-head attention | [study](docs/study-plan.md#55-multi-head-attention) · [build](docs/build-plan.md#55-multi-head-attention) | `multi-head-attention` | `model/attention.py` |  | ⬜ |
| 5.6 | Causal masking | [study](docs/study-plan.md#56-causal-masking) · [build](docs/build-plan.md#56-causal-masking) | `causal-mask` | `model/attention.py` |  | ⬜ |
| 6.1 | Residual connections and pre-norm | [study](docs/study-plan.md#61-residual-connections-and-pre-norm) · [build](docs/build-plan.md#61-residual-connections-and-pre-norm) | `pre-norm` | `model/transformer.py` |  | ⬜ |
| 6.2 | RMSNorm | [study](docs/study-plan.md#62-rmsnorm) · [build](docs/build-plan.md#62-rmsnorm) | `rmsnorm` | `model/norm.py` | E2 | ⬜ |
| 6.3 | Rotary positional embeddings | [study](docs/study-plan.md#63-rotary-positional-embeddings) · [build](docs/build-plan.md#63-rotary-positional-embeddings) | `rope` | `model/rope.py` |  | ⬜ |
| 6.4 | SwiGLU | [study](docs/study-plan.md#64-swiglu) · [build](docs/build-plan.md#64-swiglu) | `swiglu` | `model/ffn.py` |  | ⬜ |
| 6.5 | Grouped-query attention | [study](docs/study-plan.md#65-grouped-query-attention) · [build](docs/build-plan.md#65-grouped-query-attention) | `gqa` | `model/attention.py` |  | ⬜ |
| 6.6 | KV caching | [study](docs/study-plan.md#66-kv-caching) · [build](docs/build-plan.md#66-kv-caching) | `kv-cache` | `model/kv_cache.py` | E5 | ⬜ |
| 6.7 | Decoder-only transformer | [study](docs/study-plan.md#67-decoder-only-transformer) · [build](docs/build-plan.md#67-decoder-only-transformer) | `transformer` | `model/transformer.py` |  | ⬜ |
| 7.1 | Training loop and data pipeline | [study](docs/study-plan.md#71-training-loop-and-data-pipeline) · [build](docs/build-plan.md#71-training-loop-and-data-pipeline) | `training-loop` | `training/train.py` |  | ⬜ |
| 7.2 | Learning-rate schedules and warmup | [study](docs/study-plan.md#72-learning-rate-schedules-and-warmup) · [build](docs/build-plan.md#72-learning-rate-schedules-and-warmup) | `lr-schedule` | `training/schedule.py` | E3 | ⬜ |
| 7.3 | Batch size and gradient accumulation | [study](docs/study-plan.md#73-batch-size-and-gradient-accumulation) · [build](docs/build-plan.md#73-batch-size-and-gradient-accumulation) | `grad-accum` | `training/train.py` |  | ⬜ |
| 7.4 | Mixed precision | [study](docs/study-plan.md#74-mixed-precision) · [build](docs/build-plan.md#74-mixed-precision) | `mixed-precision` | `training/train.py` |  | ⬜ |
| 7.5 | Gradient clipping and instability | [study](docs/study-plan.md#75-gradient-clipping-and-instability) · [build](docs/build-plan.md#75-gradient-clipping-and-instability) | `grad-clip` | `training/optim.py` |  | ⬜ |
| 7.6 | Data quality | [study](docs/study-plan.md#76-data-quality) · [build](docs/build-plan.md#76-data-quality) | `data-quality` | `training/data.py` | E8 | ⬜ |
| 7.7 | Model size versus training tokens | [study](docs/study-plan.md#77-model-size-versus-training-tokens) · [build](docs/build-plan.md#77-model-size-versus-training-tokens) | `scaling` | `systems/accounting.py` | E4 | ⬜ |
| 8.1 | GPU memory hierarchy and arithmetic intensity | [study](docs/study-plan.md#81-gpu-memory-hierarchy-and-arithmetic-intensity) · [build](docs/build-plan.md#81-gpu-memory-hierarchy-and-arithmetic-intensity) | `arithmetic-intensity` | `—` |  | ⬜ |
| 8.2 | Profiling | [study](docs/study-plan.md#82-profiling) · [build](docs/build-plan.md#82-profiling) | `profiling` | `systems/profile.py` |  | ⬜ |
| 8.3 | Memory budget | [study](docs/study-plan.md#83-memory-budget) · [build](docs/build-plan.md#83-memory-budget) | `memory-budget` | `systems/accounting.py` | E6 | ⬜ |
| 8.4 | Data parallelism and all-reduce | [study](docs/study-plan.md#84-data-parallelism-and-all-reduce) · [build](docs/build-plan.md#84-data-parallelism-and-all-reduce) | `ddp` | `systems/ddp.py` | E7 | ⬜ |
| 8.5 | Tensor and pipeline parallelism | [study](docs/study-plan.md#85-tensor-and-pipeline-parallelism) · [build](docs/build-plan.md#85-tensor-and-pipeline-parallelism) | `model-parallelism` | `—` |  | ⬜ |
| 8.6 | Memory-efficient attention | [study](docs/study-plan.md#86-memory-efficient-attention) · [build](docs/build-plan.md#86-memory-efficient-attention) | `flash-attention` | `model/attention.py` |  | ⬜ |
| 8.7 | Inference batching and KV-cache memory | [study](docs/study-plan.md#87-inference-batching-and-kv-cache-memory) · [build](docs/build-plan.md#87-inference-batching-and-kv-cache-memory) | `inference` | `systems/bench_inference.py` | E5 | ⬜ |

## Milestones

| Milestone | Due | Status |
| --- | --- | --- |
| M0 Foundation: layout, CI, bigram baseline | done | ✅ |
| [M1 Representation](docs/build-plan.md#m1-representation-end-of-week-5): BPE, attention, E1 | end of week 5 | ⬜ |
| [M2 Architecture](docs/build-plan.md#m2-architecture-end-of-week-6): `TransformerLM`, parameter count, KV cache | end of week 6 | ⬜ |
| [M3 Trained model](docs/build-plan.md#m3-trained-model-end-of-week-7): 10–30M model, ablations E2–E4 | end of week 7 | ⬜ |
| [M4 Systems](docs/build-plan.md#m4-systems-end-of-week-8): profiler, memory budget, DDP, inference E5–E7 | end of week 8 | ⬜ |
| [M5 Graduation](docs/build-plan.md#m5-graduation): `docs/report.md` | end of month | ⬜ |

## Development

Keep implementation in `src/lm_scratch/`, small deterministic tests in `tests/` and
experiment write-ups in `experiments/`. Keep datasets (`data/`), runs (`runs/`) and
checkpoints local; they are ignored by Git. CI runs lint, format and tests on every
push and pull request.

This is an independent study project. If you take CS336 for credit, follow the course
rules on AI assistance and submissions.
