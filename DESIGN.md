# Design

Question: does a market-neutral long-short portfolio of crypto perpetual futures, built from a few well-known signals,
make money after fees, slippage and funding, on data not used to design it?

## Periods (fixed before any result was computed)

- Warm-up: 2020-01-01 to 2020-06-30. Development: 2020-07-01 to 2023-12-31. Test: 2024-01-01 to 2026-11-30.
- All choices (signals, combination, rebalancing) are made on development data. They are committed in `config.json`,
  then the test period is run once. Whatever comes out is reported.
- Every configuration evaluated in development is logged in `results/trials.csv` and counted in the deflated Sharpe ratio.

## Timing convention

A row labelled D is the UTC day [D 00:00, D+1 00:00). Information in row D is known at the close of D.
`target.loc[D]` uses rows <= D only. It is traded during D+1 at that day's VWAP (quote volume / base volume).
Funding stamped at time T belongs to the day containing the instant just before T (after rounding T to the nearest
hour), so day D holds the stamps at D 08:00, D 16:00 and D+1 00:00.

## Modules (`src/cfb/`)

`data.py`
- `download(root="data")`: from the official bucket https://s3-ap-northeast-1.amazonaws.com/data.binance.vision ,
  monthly files `data/futures/um/monthly/klines/{SYM}/1d/` and `.../fundingRate/{SYM}/`, 2020-01 to 2026-11, for EVERY
  symbol ending in USDT found by listing the bucket, delisted ones included. SHA-256 checked. Resumable, parallel.
- `load_panel(root="data", start=None, end=None) -> Panel`; dataclass of wide float DataFrames, daily tz-naive index without
  gaps, sorted columns = symbols: `open, high, low, close, vwap, quote_volume, funding`. NaN where the contract did not
  trade. `funding` = sum of rates paid that day (0 where traded but no stamp; report how often). `Panel.slice(end)`.
  Cached as parquet, written atomically.
- `EXCLUDED`: stablecoins, index contracts, and contracts on stocks, metals or other non-crypto assets, with reasons.
- `universe(panel, n=50, min_history=90, adv_window=30) -> bool DataFrame`: top n by trailing median quote volume, with at least
  min_history days of data, traded on day D. Point in time.
- `quality_report(panel) -> dict` for `results/data_quality.json`: counts, delisted, gaps, relisted or rescaled contracts
  (a symbol whose prices jump because it was suspended, renamed or redenominated must be found and handled), duplicated rows,
  VWAP outside [low, high].

`signals.py`. Each takes a Panel, returns a wide DataFrame, higher = expected to do better, rows use data <= D.
- `momentum(p, lookback, skip=0)`, `reversal(p, lookback)`, `carry(p, lookback)` = minus mean funding,
  `low_vol(p, lookback)`, `residual_momentum(p, lookback, beta_window=60)` (beta to the equal-weight universe return removed),
  `volume_trend(p, short, long)` = minus log ratio of short to long average quote volume.
- `rank_normalise(x, mask) -> DataFrame`: cross-sectional rank within the universe, mapped to [-1, 1], mean 0, NaN outside.
- `combine(list_of_ranked, weights=None)`.
- `walk_forward_ml(p, features: dict, mask, model="ridge"|"gbm", horizon=5, refit="MS", min_train_days=365, start=None)`: scores from a model
  refitted monthly on past data only. Label = forward return over `horizon` days starting with the day after the trading day, demeaned
  across the universe. A training row is used only if its label ended on or before the refit date.

`portfolio.py`
- `build_targets(score, mask, panel, vol_window=30, gross=1.0, max_weight=0.10, beta_neutral=True, vol_target=0.10, rebalance_every=1, band=0.0)`
  -> weights as a fraction of NAV. Weight proportional to score / volatility; net zero dollars and zero beta to the equal-weight
  universe return; capped; then scaled so the trailing-covariance forecast of annual volatility equals `vol_target`, with gross exposure at most
  `max_gross=3.0`. 365 days a year. `rebalance_every=k`: hold the target between rebalances. NaN-free output; 0 outside the universe.

`engine.py`
- `Costs(fee_bps=5.0, half_spread_bps=<per-symbol DataFrame or float>, impact_coef=1.0)`; slippage in return units =
  half spread + impact_coef * daily vol * sqrt(trade value / trailing 30-day median daily volume), volumes and vol as of D-1.
- `run(targets, panel, costs, capital=1e6, band=0.0) -> Result`. Works in units and cash, not return shortcuts. On day d: old units earn
  vwap_d - close_{d-1}; order size in units = targets.loc[d-1] * NAV_{d-1} / close_{d-1}; trade at vwap_d; new units earn close_d - vwap_d;
  funding paid = mean(old, new units) * vwap_d * funding_d (longs pay when positive). If the contract did not trade on d, no trade, no
  P&L. If a contract has permanently stopped (no later rows in the whole panel), positions are closed at its last close with costs on the first day it is missing;
  that is the only use of later data and must be commented. `band`: skip a trade when |target - current weight| < band * |target| unless target is 0
  or changes sign.
- `Result`: daily DataFrame `nav, ret, price, funding, fees, slippage, turnover, gross, net` (components as fractions of prior-day NAV, summing to `ret`),
  and `positions`, `trades` weights. Identity ret = price + funding - fees - slippage tested.

`stats.py`
- `summary(ret)`: annual return, vol, Sharpe (365), max drawdown, longest drawdown days, skew, kurtosis, hit rate.
- `block_bootstrap(ret, stat, block=20, n=5000, seed=0)` stationary bootstrap interval; `paired_bootstrap` for the difference of two series.
- `probabilistic_sharpe`, `deflated_sharpe(ret, trial_sharpes)` (Bailey and Lopez de Prado 2014), checked by hand against the formula.
- `newey_west_alpha(ret, factors, lags=10)`; `information_coefficient(score, panel, mask, horizon)`.

`cli.py`: `download`, `develop`, `test`, `figures`.

Style: short, plain, typed NumPy/pandas. No frameworks. Each module well under 300 lines. Comments only for the non-obvious.
Tests use synthetic data, plant errors to check that they are caught, and include a look-ahead test: changing rows > D must not
change signals, targets or P&L up to D.

## Development plan (written before any strategy was evaluated)

Portfolio settings are fixed and not searched: top 50 contracts, 10% volatility target, 10% cap at gross 1, dollar and beta neutral, capital of
1 million USDT, 5 bps taker fee (Binance's standard rate), the measured spread rule, impact coefficient 1.

1. **Single signals, daily rebalancing (14 trials).** Momentum 7, 14, 28, 56; residual momentum 14, 28; reversal 1, 3; carry 3, 7, 14;
   low volatility 30, 60; volume trend 5/30.
2. **Selection.** From each family take the variant with the best net Sharpe. The family enters the combination only if that variant has a positive net
   Sharpe in both halves (Jul 2020 to Dec 2021, Jan 2022 to Dec 2023).
3. **Combination (9 trials).** Equal weight, ridge and gradient boosting (the ML models see all 14 signals), each rebalanced every 1, 3 and 7 days, compared from
   2021-07-01 because the ML models need a year of training. The best net Sharpe wins, but an ML model must beat the best equal-weight version
   by at least 0.2 to be chosen.
4. Commit `config.json`, then run the test period once.

## Round 1 outcome and round 2 plan (written before round 2 was run; test period still unseen)

**Round 1 chose nothing.** No signal was profitable after costs in both halves of the development period. Before costs most were profitable, but trading daily
costs 6 to 43% a year (corrected after the test; first written as 9 to 27%), and 2022-2023 was much weaker than 2020-2021. Kept in `results/trials_round1.csv`.

The plan had a flaw: it judged each signal alone at daily rebalancing, where costs swamp any slow signal. Cost assumptions stay as they were. Round 2 changes:

1. **Screen before costs.** A family's variant is the one with the best Sharpe before fees and slippage (funding included); it must be positive in both halves.
2. **Trade slowly.** The position held is the average of the last k daily targets (overlapping portfolios, as in Jegadeesh and Titman 1993), k = 7, 14, 28.
   This cuts turnover and does not depend on the weekday of rebalancing.
3. **Selection is after costs**, over equal weight, ridge and gradient boosting (9 trials), from 2021-07-01, with the same 0.2 hurdle for ML.
4. The winner is locked and tested whatever its development Sharpe is. There is no round 3.

All 23 trials (14 + 9) count in the deflated Sharpe ratio. The equal-weight screen uses the whole development period, so its development result is
in-sample; only the test period is a fair measure.

## Test plan (written after `config.json` was chosen, before the test period was run)

- **Headline:** the locked configuration, 2024-01-01 to 2026-11-30, 1 million USDT, base costs. Models keep refitting monthly on past data only.
- **Success** means a net Sharpe ratio whose 95% bootstrap interval excludes zero. Anything else is reported as "not shown to work".
- **Also reported, not selected from:** equal weight and ridge at the same holding period; each calendar year; long and short legs; exposure to Bitcoin
  and to the equal-weight market (Newey-West alpha); before-cost result; costs with double the spread, double and half the impact, and maker fees;
  capital from 100 thousand to 50 million; one extra day of delay; portfolios of 30 and 100 contracts.

# Second strategy: funding carry, hedged with spot

## Why a second strategy, and what was already known

The first strategy lost money on its test and stays reported as it is. This one is a different idea, not a repair: hold a coin in the spot market, short
the same amount of its perpetual future, and collect the funding that leveraged buyers pay. The coin's price cancels out. The reason for a profit is
known in advance: traders pay for leverage and few people can take the other side (Schmeling, Schrimpf and Todorov, "Crypto carry", BIS Working Paper 1087).

**This test is less clean than the first.** The calendar period is the same. Before writing this I had seen that ranking coins by funding
earned less in 2024 to 2026 than before, and the average size of funding in that period. I had not seen any spot-hedged result, spot price or spot-futures return.

## Rules fixed in advance

- **Pairs:** contracts whose coin also trades against USDT on Binance spot; names with a multiplier (1000SHIB) are matched to the coin. Both sides need 90 days of history.
  Universe: top 50 perpetuals by volume, as before, then only those with a spot market of at least 1 million USDT median daily volume.
- **Capital:** at most two thirds of NAV in spot and the same amount short in perpetuals, leaving one third as margin. At most 10% of NAV per coin per side. Unused cash earns nothing.
- **Signal:** mean funding over the last L days, as an annual rate. Enter above T, leave below T/2, or when a coin leaves the universe. Equal amount per coin:
  two thirds of NAV divided by the number held, capped at 10%.
- **Trading:** next day's VWAP on both sides. A trade is skipped if it changes a position by less than 20%; both sides use the same rule and the same units, so the hedge holds.
- **Costs:** 5 bps fee on perpetuals and 10 bps on spot, the spread rule on both with spot charged double, impact on each side's own volume, actual funding. Capital of 1 million USDT.
- **Benchmark:** the result must beat 3-month US Treasury bills, because the capital is tied up. Sharpe ratios are on returns above bills.

## Choice and test

- Development 2020-07-01 to 2023-12-31. Trials: L in 3, 7, 14 days and T in 5%, 10%, 20% a year (9 trials). Best Sharpe after costs wins, but if a neighbour on the grid is less than
  half as good, take the best average over neighbours instead.
- **Before locking**, this time: results by year, without the best coin, double costs, one more day of delay, top 30 and top 100.
- Then the test, 2024-01-01 to 2026-11-30, is run once. Success: a 95% bootstrap interval for the return above bills that excludes zero.

# Third strategy: published trend rule, and the mix (written before any carry or trend result was computed)

I searched YouTube, papers and blogs for strategies with evidence. Large public backtest sweeps agree that almost nothing survives, and that
trend following is the most common exception ([1](https://www.youtube.com/watch?v=tIvfmm1oETw), [2](https://www.youtube.com/watch?v=6B3ibD1T0KQ)). The most careful version is Zarattini, Pagani and Barbon,
["Catching Crypto Trends"](https://concretumgroup.com/catching-crypto-trends-a-tactical-approach-for-bitcoin-and-altcoins/) (2025). I use their rule as published, with **nothing tuned**:

- For each lookback of 5, 10, 20, 30, 60, 90, 150, 250 and 360 days: buy when the close is the highest close of the lookback; exit when it falls below a trailing stop, which is the
  highest value so far of the midpoint between the highest and lowest close of the lookback. Long only.
- Each position targets 25% annual volatility from 90-day returns, with leverage of at most 2. Average over the nine lookbacks.
- Universe: the 20 perpetuals with the highest trailing volume and a year of history (all available history in 2020), 1/20 of capital each. Same engine, delay, fees, spread, impact and funding as before. Trades below 20% of a position are skipped.

**Mix (the headline):** half of capital in carry, half in trend, rebalanced daily to targets. One earns steady income and loses in rare
shocks; the other loses small amounts often and gains in large moves. Trend is not market neutral, so its exposure to Bitcoin is reported.

**How clean is the test?** The trend paper's data ends in March 2025 and the videos cover up to 2026, so they already suggest trend worked for part of 2024 to 2026. The only period that neither the
paper nor my rules could have used is **April 2025 to November 2026**; it is reported separately. With the first strategy, four things
are now tested on the same calendar period (first strategy, carry, trend, mix), so p-values are also shown after a Holm correction for four tests.
Every result is reported, whichever way it goes. There is no fourth strategy.

## Changed after the development run, before the test

- **Interest on idle cash.** The first version charged the bill rate on all capital while paying nothing on idle cash, so a strategy that rightly stayed out of the
  market in 2022 looked like it lost. Idle cash is now held in bills, and only capital in use is charged: spot in full, plus margin of half the contracts' size. The
  strict version is still reported as `sharpe_idle_cash_unpaid`.
- **Development warnings, noted before the test:** the carry profit comes from 2020 and 2021, and disappears if all costs double; the chosen setting (14 days, 20%) sits at the edge of the grid.
- **An independent audit before the test found three reporting errors, now fixed:** "without the best coin" dropped only one side of coins whose contract is quoted in
  thousands; intervals failed when a resample held only idle days; and p-values used the Sharpe ratio although success was defined on the return. It found no error in the strategies or the accounting.
  Three coins sold in thousands on spot too (SATS, CAT, CHEEMS) were missing and were added.
- **Known limits, accepted:** a pair is dropped when contract and spot price differ by over 5% (not the same coin). Drift within the 20% band can take capital in use above 100%, and forced liquidation is not
  modelled. The deflated Sharpe ratio of carry in development is about 0.02, far below 0.95: the grid gives no statistical comfort.
