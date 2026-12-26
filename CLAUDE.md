# Crypto factor backtest

Read this and `DESIGN.md` before starting work.

- Never commit market data. `data/` is git-ignored.
- Every number in README.md must come from a file in `results/`.
- The test period (2024-01-01 onward) is run once, after `config.json` is committed. Do not look at its returns before that.
- Fast tests: `OPENBLAS_NUM_THREADS=1 pytest -q -n 4`.

## Lessons
