"""How much could the development result be trusted? Development data only."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import signals as sg
from . import stats
from .data import load_panel, universe
from .research import DEV_END, ML_START, backtest, compute_signals, daily

LATE_START = "2022-02-15"  # common window for the training-history test
_state: dict = {}


def _init(root: str) -> None:
    p = load_panel(root, end=DEV_END)
    mask = universe(p)
    _state.update(p=p, mask=mask, sigs=compute_signals(p, mask), hold=json.loads(Path("config.json").read_text())["hold"])


def _sharpes(score: pd.DataFrame, start: str) -> tuple[float, float]:
    d = daily(backtest(score, _state["p"], _state["mask"], start, DEV_END, hold=_state["hold"]), start)
    return stats.sharpe(d.price + d.funding), stats.sharpe(d.ret)


def _task(job: tuple) -> tuple[str, str, float, float]:
    kind, key = job
    p, mask, sigs = _state["p"], _state["mask"], _state["sigs"]
    if kind == "contracts":
        m = universe(p, n=int(key))
        score = sg.walk_forward_ml(p, compute_signals(p, m), m, model="gbm")
        d = daily(backtest(score, p, m, ML_START, DEV_END, hold=_state["hold"]), ML_START)
        return kind, str(key), stats.sharpe(d.price + d.funding), stats.sharpe(d.ret)
    if kind == "random":
        x = pd.DataFrame(np.random.default_rng(int(key)).normal(size=mask.shape), mask.index, mask.columns)
        res = _sharpes(sg.rank_normalise(x, mask), ML_START)
    elif kind == "horizon":
        res = _sharpes(sg.walk_forward_ml(p, sigs, mask, model="gbm", horizon=int(key)), ML_START)
    else:
        late = mask.copy()
        late.loc[late.index < pd.Timestamp(key)] = False  # rows outside the universe are not trained on
        res = _sharpes(sg.walk_forward_ml(p, sigs, late, model="gbm", min_train_days=180), LATE_START)
    return kind, str(key), *res


def robustness(root: str = "data", out: str = "results") -> pd.DataFrame:
    jobs = [("horizon", h) for h in (1, 3, 5, 10, 14)]
    jobs += [("training starts", d) for d in ("2020-04-01", "2020-09-01", "2021-01-01", "2021-03-01", "2021-05-01", "2021-06-01")]
    jobs += [("contracts", n) for n in (30, 50, 100)]
    jobs += [("random", s) for s in range(100)]
    with ProcessPoolExecutor(4, initializer=_init, initargs=(root,)) as ex:
        t = pd.DataFrame(ex.map(_task, jobs), columns=["check", "value", "sharpe_before_costs", "sharpe"])
    t.round(4).to_csv(f"{out}/robustness.csv", index=False)
    return t
