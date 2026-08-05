# Reproducibility protocol

## Environment

Recommended environment:

- Python 3.11;
- NumPy 1.26 or later;
- SciPy 1.12 or later;
- PyTorch 2.2 or later;
- CPU execution for the default notebook.

## Randomness

The default seed is `20260805`. The seed controls:

- synthetic market-state parameters;
- bid-ask spread perturbations;
- train/test state selection;
- neural-network initialization;
- training permutations.

## Minimum experiment record

Every reported run should record:

- Git commit hash;
- Python and dependency versions;
- operating system;
- CPU/GPU model;
- thread count;
- random seed;
- number of market states;
- grid dimensions;
- model dimensions;
- optimizer and learning rate;
- number of epochs;
- training time;
- evaluation domain;
- all residual thresholds.

## Notebook execution

From the repository root:

```bash
python -m pip install -e ".[dev]"
jupyter execute notebooks/01_projection_consistent_lsv_operator.ipynb
```

Alternatively use `nbclient` or execute all cells inside JupyterLab.

## Result interpretation

Do not compare timing results across machines without hardware normalization.
Do not describe a single train/test split as a population estimate. Repeat the
experiment across seeds before making a robustness claim.
