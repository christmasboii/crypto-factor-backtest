# Crypto strategy backtests: four that looked good, none that survived

Tests four trading strategies on crypto futures, with fees, slippage and funding charged on every trade. Each was fixed before its
single run on January 2024 to November 2026. The first two were chosen on data up to 2023; the trend rule comes from a 2025 paper whose data overlaps the test until March 2025. All four made money in development. None is shown to work in the test.

| Strategy, after costs | Return a year, development | Return a year, test | Sharpe ratio, development | Sharpe ratio, test |
|---|---|---|---|---|
| 1. Machine learning on 14 signals, long and short | 12.9% | **-4.7%** | 1.72 | **-0.67** |
| 2. Funding carry, hedged with spot | 6.8% | **-1.5%** | 3.82 | **-1.84** |
| 3. Trend following, a published rule with nothing tuned | 7.1% | **-0.1%** | 0.89 | **0.00** |
| 4. Half carry, half trend | 7.6% | **-0.4%** | 1.73 | **-0.21** |

Development is Jul 2021 to Dec 2023 for the first strategy and Jul 2020 to Dec 2023 for the others. Returns leave out interest on idle cash. For strategies 2 to 4 the Sharpe ratio
is on the return above US Treasury bills, charged on the capital in use. That charge was changed after seeing development results; under
the original, stricter rule the test Sharpe ratios are -4.56, -0.58 and -1.28.

**What the project shows:** a good backtest is easy to produce and says little. These tests were strict enough to reveal that before any money was at risk.

# First strategy: machine learning on 14 signals

![Return after costs](figures/equity.png)

| | Development | Test |
|---|---|---|
| 95% interval of the Sharpe ratio | 0.39 to 3.00 | -1.86 to 0.63 |
| Volatility a year | 7.2% | 6.8% |
| Worst fall from a peak | -6.1% | -15.0% |

The good development result may have come from picking the best of 23 versions, from a market that changed, or both; this data cannot separate them.

## How the test was kept honest

- **Plan first.** Periods, signals, costs and selection rules were written in [DESIGN.md](DESIGN.md) before each run, and the git history shows the order.
- **Every attempt is counted.** The first round of 14 signals at daily trading selected nothing, because fees and slippage of 6 to 43% a year ate
  most signals. A second, pre-written round traded slowly. All 23 versions are in [trials.csv](results/trials.csv).
- **Dead coins are included.** 177 of the 695 crypto contracts stopped trading, LUNA and FTT among them. Leaving them out would
  bias the result.
- **No future data in decisions.** A signal from one day's close trades at the next day's average price. Tests change future prices and check that nothing earlier moves.
- **Two sets of books.** The tests include a second, slower version of the profit accounting, written differently, that must agree with the main one.

## How it works

1. **Signals:** momentum, momentum with the market removed, short-term reversal, carry (funding paid or received), low volatility and volume trend.
2. **Model:** gradient boosting, refitted monthly on past data only, predicts each coin's next five days relative to the others.
3. **Portfolio:** long the best, short the worst, sized by volatility, with zero net dollars and zero market beta. The position is the average of the last 14 daily targets, which cuts trading.
4. **Costs:** 5 bps [fee](https://www.binance.com/en/support/faq/360033544231), half the bid-ask spread, price impact that grows with the square root of
   order size, and the funding actually paid. The spread rule is fitted to [40 measured contract-days](results/spread_sample.csv).

## Why the first strategy failed

This section was written after the test. It explains the result and was not used to change the strategy.

![Signals in both periods](figures/signals.png)

- **Costs were not the reason.** The Sharpe ratio before fees and slippage was already -0.47, and fees and slippage took only 1.4% a year.
- **Signal results shifted.** Carry, the strongest in development, fell from 1.22 to 0.31. Volume trend went from 0.60 to -1.74, and seven-day
  momentum from -0.11 to 1.37. Each figure has a standard error of about 0.6
  (one over the square root of the years), so much of this could be chance.
- **Ranking coins slightly right was not enough.** The 14-day rank correlation was 0.06, but the top-scored fifth returned 0.2% less than the
  average coin over the next 14 days (0.7% more in development). Before costs, longs lost 6.9% in total and shorts 3.5%.
- **A few days did most of the damage.** The ten worst days cost 18.0% in total, against 10.4% earned on the ten best.

## Warning signs in the development data

Except for the deflated Sharpe ratio, these checks were run only after the test. They should have come before locking.

| Check on development data | Result |
|---|---|
| Deflated Sharpe ratio (confidence that the true Sharpe beats the best expected by luck from 23 attempts) | 0.04 to 0.62, depending on how the attempts are measured; 0.95 is the usual bar |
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

# Second round: carry, trend and a mix

After the first strategy failed I looked for ideas with evidence from elsewhere, and wrote the plan before computing any result.

- **Funding carry.** Hold a coin and short the same amount of its perpetual future. The price moves cancel, and the short side collects the funding that leveraged buyers
  pay. [Research from the BIS](https://www.bis.org/publ/work1087.htm) documents the size of this gap. Two settings were chosen from a grid of nine.
- **Trend following.** The rule from ["Catching Crypto Trends"](https://concretumgroup.com/catching-crypto-trends-a-tactical-approach-for-bitcoin-and-altcoins/) (2025): buy at new highs over nine
  horizons from 5 to 360 days, and leave at a trailing stop. Used as published, on the 20 most traded contracts.

![Second round](figures/second_round.png)

| Test, Jan 2024 to Nov 2026 | Carry | Trend | Mix |
|---|---|---|---|
| Return above bills a year, 95% interval | -4.6% to -0.1% | -7.9% to 8.8% | -5.0% to 3.9% |
| Worst fall from a peak | -7.9% | -12.1% | -8.1% |
| Return a year since April 2025, after the trend paper's data ends | -2.4% | -1.0% | -1.4% |

**What happened, looking back:**

- **Carry:** most of the profit came from 2020 and 2021, with small losses in 2022 and 2023. It returned 1.5% in 2024, less than Treasury bills,
  then lost about 3% in both 2025 and 2026. In the test, costs (3.4% a year) were larger than the funding collected (2.6%).
- **Trend:** it made 4.8% in 2024, then lost 3.6% in 2025 and 1.2% in 2026. Its worst fall was 12% against Bitcoin's 53%, mainly because only
  9% of capital was invested on average. Bitcoin returned 12.4% a year.
- **The deflated Sharpe ratio for carry was 0.01 in development.** That warning was written down before the test, and the test agreed with it.

**This test is less clean than the first.** It uses the same calendar period, and I had already seen that ranking coins by funding earned less after 2024. After correcting for four strategies
(Holm), no result differs from zero: the smallest p-value is 0.15, and it belongs to a loss.

# Code and data

## Run it

```bash
pip install -e ".[dev]"
pytest -q -n 4          # no download needed; tests on real data skip themselves

cfb download            # 47,000 small files from Binance's public archive, checksums verified, about 10 minutes
cfb develop             # the choices and trials.csv, on data to 2023
cfb robustness          # the warning signs above
cfb test                # refuses to run if results/test.json exists
cfb diagnose            # why the first strategy changed
cfb spot                # spot prices for the hedge, about 6 minutes
cfb develop2            # carry, trend and mix, on data to 2023
cfb test2               # refuses to run if results/test2.json exists
cfb figures
```

| File | What it does |
|---|---|
| `archive.py`, `data.py`, `excluded.py` | Download, cleaning, relisted coins, daily universe |
| `signals.py` | The 14 signals and the monthly refitted models |
| `portfolio.py` | Neutral, volatility-scaled weights |
| `engine.py`, `spreads.py` | Daily accounting in units and cash; costs |
| `stats.py` | Bootstrap intervals, deflated Sharpe, Newey-West |
| `research.py`, `robustness.py`, `diagnose.py` | First strategy: development, the single test, checks, explanation |
| `spot.py`, `strategies.py`, `research2.py` | Spot data; carry and trend rules; second round |

## Limits

- **Spreads before May 2023 are not measured.** They use the fitted rule, with a margin of 1.25 to 2 times for 2020 to 2022 and none for early 2023.
- **Orders are assumed to fill at the day's average price,** which is optimistic on crash days.
- **Some funding is missing** from the archive mainly for three coins (ICP, TLM and the first BNX), and is counted as zero.
- **The list of excluded contracts was made by hand** in 2026. It removes stocks, metals and stablecoins that trade on the same exchange.
- **The first strategy's volatility target was 10% but about 7% was realised,** because averaging 14 days of targets shrinks positions.
- **Not modelled:** margin calls, forced liquidation and exchange failure. Carry sometimes used more than its capital, because positions drift between trades.
- **The test period is now used up.** Any new idea needs data from December 2026 onward.

## Data and licence

Market data comes from [Binance Vision](https://data.binance.vision/) under its
[dataset terms](https://data.binance.vision/Binance_Vision-Terms_of_Use.pdf) (CC BY-NC-SA 4.0, non-commercial). No raw data files are in this repository.
The code is MIT licensed; `results/` and `figures/` are CC BY-NC-SA 4.0. This is a student project with no connection to Binance, and nothing here is financial advice.
