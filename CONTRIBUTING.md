# Contributing

Thank you for contributing to Alpha Stochastic Research.

## Research requirements

Every pull request that changes a quantitative result should include:

1. the hypothesis or defect being addressed;
2. a reproducible test or experiment;
3. numerical sanity checks;
4. a description of assumptions and limitations;
5. updated documentation when public behavior changes.

## Development workflow

```bash
git clone https://github.com/Alpha-Stochastic-Research/asr-lsv-operator.git
cd asr-lsv-operator
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pytest
ruff check src tests scripts
```

Create a feature branch, use clear commits, and open a pull request. Direct
commits to protected branches should be disabled in the GitHub repository
settings.

## Scientific integrity

Do not claim replication of published results unless the complete experimental
budget, data generation, hyperparameters, random seeds, hardware, and
uncertainty analysis have been matched or explicitly reconciled.
