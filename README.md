# Final Project Code Only

This repository contains only the code needed to:

- run the reported H1 and H2 experiments,
- train and evaluate PPO,
- run scratch-search baselines,
- regenerate the report and slide figures.

## Scope

- `cbo_flow/`
  - experiment runners
  - RL environment and training code
  - baseline search code
  - configs used by the reported runs
- `plotting/report/`
  - report figure generation scripts
- `plotting/slides/`
  - slide figure generation scripts
- top-level environment and shell runner files

## Excluded on purpose

- raw simulator datasets
- full run caches
- compiled PDFs
- LaTeX sources for the paper/slides
- copied result artifacts

## Upstream context

The code was curated from:

- `/mnt/SHARE/cBO`
- `/mnt/SHARE/AAI/Final_Project_Organized`

This repo is intended as a minimal submission-facing code package rather than the full working archive.

## Quick start

1. Read [DATA.md](DATA.md) and place the required Egg datasets at the repository root.
2. Create the environment from `environment.yml`.
3. Make sure the `flow` simulator is installed and on `PATH`.
4. Run the check in [SMOKE_TEST.md](SMOKE_TEST.md).
5. Use [REPRO.md](REPRO.md) for H1/H2 and figure-generation commands.
