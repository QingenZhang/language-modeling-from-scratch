# EN · <Question as a short title>

<!-- Copy this folder to experiments/eNN-<slug>/. Fill in the first four sections
     BEFORE running anything. -->

Component: [<name>](../../docs/notes/<slug>.md) · Plan: [Build plan, experiments](../../docs/build-plan.md#experiments)

## Question

## Hypothesis

What you expect and why. Written before the first run.

## Setup

| | |
| --- | --- |
| Independent variable | |
| Held fixed | model config, data, tokens, schedule, ... |
| Metric | |
| Seeds | at least 2 per arm |
| Hardware | |
| Commit | |

Command:

```sh
uv run python -m lm_scratch.training.train --config experiments/eNN-<slug>/<arm>.toml --seed 0
```

## Results

Summary numbers in `results/summary.csv`; figures in `results/*.png`.

| Arm | Seed | Metric | Notes |
| --- | --- | --- | --- |

## Conclusion

Was the hypothesis right? What are the limits of this evidence? What is the next decision?
