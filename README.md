# Crypto factor backtest: a market-neutral strategy that did not survive its test

Buys and shorts the 50 most traded crypto perpetual futures using 14 signals and a machine-learning model, with fees, slippage and
funding charged on every trade. All choices were made on data up to 2023. The strategy was then locked and run **once** on 2024 to 2026.

| After all costs | Development, Jul 2021 to Dec 2023 | Test, Jan 2024 to Nov 2026 |
|---|---|---|
| Sharpe ratio | 1.72 | **-0.67** |
| 95% interval | 0.39 to 3.00 | -1.86 to 0.63 |
| Return a year | 12.9% | **-4.7%** |
| Volatility a year | 7.2% | 6.8% |
| Worst fall from a peak | -6.1% | -15.0% |

**Conclusion: this strategy is not shown to work.** The backtest looked good because the best of many versions was picked, not because
the edge was real. The value here is a test strict enough to reveal that before any money was at risk.

![Return after costs](figures/equity.png)

## How the test was kept honest

- **Plan first.** Periods, signals, costs and selection rules were written in [DESIGN.md](DESIGN.md) before each run, and the git history shows the order.
- **Every attempt is counted.** The first round of 14 signals at daily trading selected nothing, because costs of 9 to 27% a year ate most
  signals. A second, pre-written round traded slowly. All 23 versions are in [trials.csv](results/trials.csv).
- **Dead coins are included.** 177 of the 695 crypto contracts stopped trading, LUNA and FTT among them. Leaving them out would
  flatter any strategy.
- **No future data in decisions.** A signal from one day's close trades at the next day's average price. Tests change future prices and check that nothing earlier moves.
- **Checked before the test.** A separate from-scratch rewrite of the equal-weight version gave the same Sharpe to three decimals.

## How it works

1. **Signals:** momentum, momentum with the market removed, short-term reversal, carry (funding paid or received), low volatility and volume trend.
2. **Model:** gradient boosting, refitted monthly on past data only, predicts each coin's next five days relative to the others.
3. **Portfolio:** long the best, short the worst, sized by volatility, with zero net dollars and zero market beta. The position is the average of the last 14 daily targets, which cuts trading.
4. **Costs:** 5 bps [fee](https://www.binance.com/en/support/faq/360033544231), half the bid-ask spread, price impact that grows with the square root of
   order size, and the funding actually paid. The spread rule is fitted to [40 measured contract-days](results/spread_sample.csv).

## Why it failed

This section was written after the test. It explains the result and was not used to change the strategy.

![Signals in both periods](figures/signals.png)

- **Costs were not the reason.** The Sharpe ratio before fees and slippage was already -0.47, and fees and slippage took only 1.4% a year.
- **The signals changed.** Carry, the strongest in development, fell from 1.22 to 0.31. Volume trend went from 0.60 to -1.74. Seven-day
  momentum went the other way, from -0.11 to 1.37. A model trained on the past learned relationships that then moved.
- **Ranking coins correctly was not enough.** Scores were still slightly right on average (14-day rank correlation 0.06). But the coins
  ranked worst were nearly as likely as in any group to jump over 50% in two weeks (3.8%, the highest of the five groups), and that hurts a short position.
- **A few days did most of the damage.** The ten worst days cost 18.0% in total, against 10.4% earned on the ten best.

## Warning signs that were there in 2023

| Check on development data | Result |
|---|---|
| Deflated Sharpe ratio (chance the result is real, given 23 attempts) | 0.04 to 0.62, depending on how the attempts are measured; 0.95 is the usual bar |
| Training data starting March 2021 instead of January 2021 | Sharpe falls from 1.61 to 0.28 |
| Predicting 1, 3, 5, 10 or 14 days ahead | 1.00, 1.20, **1.72**, 1.59, 1.01: the version used was the peak |
| Trading 30 or 100 coins instead of 50 | 0.71 and 0.63 |
| 100 portfolios of random scores | Average -1.08 after costs, best 0.71, so the backtest does not create profit by itself |

The training-start test uses February 2022 to December 2023. All of these are in [robustness.csv](results/robustness.csv) and [development.json](results/development.json).

## Test results in more detail

| Variant on the test period | Sharpe |
|---|---|
| **Locked strategy** | **-0.67** |
| Equal weight instead of machine learning | -0.04 |
| Ridge regression | 0.04 |
| Double the spread / double the impact | -0.70 / -0.72 |
| Maker fee of 2 bps | -0.60 |
| Capital of 10 / 50 million USDT | -0.78 / -0.98 |
| One extra day of delay | -0.71 |
| 30 / 100 coins | 0.56 / -0.38 |

By year the Sharpe was -1.72, 0.35 and -0.52. The 30-coin result is not evidence of a working strategy: it is one of 12 variants, and in
development it was worse than the 50-coin version. Market exposure was close to zero (beta to Bitcoin 0.02).

## Run it

```bash
pip install -e ".[dev]"
pytest -q -n 4          # no download needed; tests on real data skip themselves

cfb download            # 47,000 small files from Binance's public archive, checksums verified, about 10 minutes
cfb develop             # the choices and trials.csv, on data to 2023
cfb robustness          # the warning signs above
cfb test                # refuses to run if results/test.json exists
cfb diagnose && cfb figures
```

| File | What it does |
|---|---|
| `archive.py`, `data.py`, `excluded.py` | Download, cleaning, relisted coins, daily universe |
| `signals.py` | The 14 signals and the monthly refitted models |
| `portfolio.py` | Neutral, volatility-scaled weights |
| `engine.py`, `spreads.py` | Daily accounting in units and cash; costs |
| `stats.py` | Bootstrap intervals, deflated Sharpe, Newey-West |
| `research.py`, `robustness.py`, `diagnose.py` | Development, the single test, checks, explanation |

## Limits

- **Spreads before May 2023 are not measured.** They use the fitted rule with a safety margin of 1.25 to 2 times.
- **Orders are assumed to fill at the day's average price,** which is optimistic on crash days.
- **Some funding is missing** from the archive for three coins (ICP, TLM and the first BNX) and is counted as zero.
- **The list of excluded contracts was made by hand** in 2026. It removes stocks, metals and stablecoins that trade on the same exchange.
- **The volatility target was 10% but about 7% was realised,** because averaging 14 days of targets shrinks positions.
- **Not modelled:** margin calls, exchange failure, and interest on cash.
- **The test period is now used up.** Any new idea needs data from December 2026 onward.

## Data and licence

Market data comes from [Binance Vision](https://data.binance.vision/) under its
[dataset terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf) (CC BY-NC-SA 4.0, non-commercial). No raw data is in this repository.
The code is MIT licensed; `results/` and `figures/` are CC BY-NC-SA 4.0. This is a student project with no connection to Binance, and nothing here is financial advice.
