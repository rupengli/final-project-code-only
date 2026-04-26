# Reproduction Guide

This repository is a code-only package for:

- running H1 fixed-case benchmarks,
- running H2 transfer benchmarks,
- regenerating report and slide figures.

## 1. Environment

Create the conda environment:

```bash
conda env create -f environment.yml
conda activate cbo-flow
```

If you prefer pip, use `requirements.txt` and install the remaining packages manually.

## 2. External requirements

You also need:

- the Egg datasets described in [DATA.md](DATA.md)
- the `flow` reservoir simulator available on `PATH`

Check that `flow` is visible:

```bash
which flow
flow --help
```

## 3. Smoke test

Before running full experiments, run a minimal environment test:

```bash
python -m cbo_flow.rl_env_smoke_test --config cbo_flow/egg_config_30x30x7.yaml --n-stages 2
```

This validates:

- Python imports
- config loading
- dataset path resolution
- simulator invocation

## 4. H1 benchmark runs

Example H1 run:

```bash
python -m cbo_flow.run_h1_suite \
  --config cbo_flow/egg_config_30x30x7.yaml \
  --n-stages 5 \
  --seeds 0 1 2 3 4 \
  --output-dir runs/h1_suite_discounted_stage5
```

## 5. H2 transfer runs

Example H2 run:

```bash
python -m cbo_flow.run_h2_transfer \
  --config cbo_flow/egg_config_30x30x7.yaml \
  --n-stages 5 \
  --train-seeds 0 1 2 3 4 \
  --train-perm 1 \
  --test-perms 2 3 4 \
  --output-dir runs/h2_transfer_stage5
```

## 6. Figure regeneration

Report figures:

```bash
python plotting/report/generate_report_figures.py
python plotting/report/plot_h2_story_alternatives.py
```

Slide figures:

```bash
python plotting/slides/regenerate_result_plots.py
python plotting/slides/regenerate_stage5_plots.py
python plotting/slides/regenerate_stage10_plots.py
python plotting/slides/regenerate_long_horizon_plots.py
```

## 7. Practical limitation

This repository is not a fully self-contained artifact. It assumes access to:

- the external Egg datasets
- the external simulator binary

Without those two pieces, others can inspect the code but cannot execute the full benchmarks.
