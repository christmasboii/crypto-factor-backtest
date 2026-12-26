# Crypto factor backtest

Read this and `DESIGN.md` before starting work.

- Never commit market data. `data/` is git-ignored.
- Every number in README.md must come from a file in `results/`.
- The test period (2024-01-01 to 2026-11-30) has now been used by four strategies. Do not test another one on it; new ideas need later data or another market.
- Fast tests: `OPENBLAS_NUM_THREADS=1 pytest -q -n 4`.

## Lessons
- **The first development plan judged slow signals at daily trading**, where costs hide everything, and selected nothing. Screen before costs, select after costs.
- **The deflated Sharpe ratio was first applied to the test run.** It corrects for picking the best of many, so it belongs on the development result.
- **"One more day of delay" first lagged only the scores**, while volatility and beta stayed current. Lag the finished targets.
- **Net Sharpe ratios of all trials overstate the spread due to luck** (costs drive it). Report the deflated Sharpe with both net and before-cost trials.
- **A positive rank correlation did not mean profit.** Check mean returns by score group and the size of the tails, not only the information coefficient.
- **Development robustness should be run before locking.** Training start, label horizon and universe size all showed fragility that the test then confirmed.
- **Monthly archive files can miss days** (26 to 28 Feb 2022 for about 50 coins). Fill gaps from the daily files.
- **A symbol can be reused for a different asset** after delisting (BNX, LIT, PUMP). Split at trading gaps.
- **A hedge has two legs with different names** (1000SHIBUSDT and spot SHIBUSDT). Dropping "a coin" by column name removed one leg and left a naked short.
- **Two-sided p-values make a loss look like a finding.** Always show the sign, and define success as an interval above zero.
- **A bootstrap Sharpe is undefined when a resample has only idle days.** Count it as zero.
- **Charging bills on all capital while idle cash earned nothing** made staying out of the market look like a loss. Charge only the capital in use.
- **High funding now sits in small coins**, where trading costs exceed it. Look at the liquidity of the coins a signal selects, not only at the signal.
