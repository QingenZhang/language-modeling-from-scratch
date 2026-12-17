# CS336 study and implementation plan

Use the [Spring 2026 schedule](https://cs336.stanford.edu/) for lectures and the
linked handouts for specifications. This is an independent study project.
If taking CS336 for credit, follow the course rules on AI assistance and submissions.

## Warm-up · What can one byte predict?

Run [the baseline](../README.md#run-the-baseline). A uniform predictor spends
eight bits on every byte because log₂(256) = 8. The bigram table can do better
when the previous byte narrows the possibilities.

1. Predict what happens when training on `ab` and scoring `aba`. Which context was
   never observed on the left side of a training pair?
2. Check your calculation against [the held-out score test](../tests/test_bigram.py).
3. Try two samples of the same text genre and then change only the validation genre.
   Record the scores and the number of predictions. What does a one-byte context miss?

## 1 · [Basics](https://github.com/stanford-cs336/assignment1-basics/blob/main/cs336_assignment1_basics.pdf)

Start with [Lecture 1](https://cs336.stanford.edu/lectures/?trace=lecture_01)
and handout §2. For each step, work out a small example on paper, write a test,
then implement the component. Use PyTorch tensor operations and autograd for the
neural model. Keep library implementations as references for tests.

| Step | Build | Check before moving on |
| --- | --- | --- |
| 1.1 | UTF-8 bytes, pre-tokenization, BPE pair counts and merges | Trace a repeated pair by hand. Test ties, overlapping matches, and document boundaries. |
| 1.2 | BPE encoding, decoding and saved vocabulary | Round-trip multilingual text, whitespace and special tokens. Measure bytes per token and throughput. |
| 1.3 | Linear layer, embeddings, RMSNorm, SwiGLU and RoPE | Check shapes, values and gradients on tiny inputs. Account for parameters and memory with [Lecture 2](https://cs336.stanford.edu/lectures/?trace=lecture_02). |
| 1.4 | Causal multi-head attention, pre-norm blocks and LM head | Change a suffix and verify all earlier logits stay fixed. |
| 1.5 | Stable cross-entropy, AdamW, warmup, cosine decay and gradient clipping | Check extreme logits and a single update against reference values. |
| 1.6 | Batch sampling, training loop, checkpointing and generation | Overfit one batch, resume a run and compare the next update. Then train on a TinyStories subset. |

**Next exercise:** before writing the BPE trainer, count adjacent pairs in
`aaaaa`. Count all overlapping occurrences, then perform a single left-to-right
merge pass. Explain why the occurrence count differs from the number of replacements.
Turn that example into the first test in `tests/test_bpe.py`.

## 2–5 · Extend the same model

| CS336 handout | Experiment | Evidence to keep |
| --- | --- | --- |
| [2 · Systems](https://github.com/stanford-cs336/assignment2-systems) | Profile a training step. Benchmark attention and later compare distributed updates with a single-process reference. | Warmed-up timings, peak memory, numerical error and hardware details. GPU kernels and multi-GPU runs need separate hardware. |
| [3 · Scaling](https://github.com/stanford-cs336/assignment3-scaling) | Vary model size and training tokens under fixed compute budgets. Fit a scaling curve. | Predict a held-out run, then record the residual. |
| [4 · Data](https://github.com/stanford-cs336/assignment4-data) | Filter and deduplicate a small corpus. Keep evaluation documents out of training. | Retained bytes, overlap checks and validation loss at equal token budgets. |
| [5 · Alignment](https://github.com/stanford-cs336/assignment5-alignment) | Compare a base model, supervised fine-tuning and reinforcement learning with a verifiable reward. | Fixed evaluation prompts, task accuracy, example failures and reward checks. |

## Experiment notes

For each run, record the question, Git commit, command, seed, hardware, data split,
tokenizer, compute budget, result and next decision. Vary one factor at a time.
Compare token perplexities only with the same tokenizer. Across tokenizers, divide
the total negative log₂ probability by the number of original bytes scored and use
the same held-out text and boundary conventions.
