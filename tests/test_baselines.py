import copy
import datetime as dt

import numpy as np

from snp500.baselines import BASELINES
from snp500.data import DayPanel
from snp500.portfolio import PortfolioConfig, dollar_neutral_weights
from snp500.sim import SimConfig, simulate
from snp500.strategies import check_causality


def market(n_days=30, n_bars=80, n=60, seed=0, reverting=0.0):
    """Random-walk prices. With `reverting` > 0, a temporary deviation is added that decays slowly
    (over many bars), so it is still there to trade after the one-bar fill delay."""
    rng = np.random.default_rng(seed)
    base = rng.uniform(20, 200, n)
    deviation = np.zeros(n)
    panels = []
    day = dt.date(2024, 1, 1)
    for _ in range(n_days):
        close = np.empty((n_bars, n))
        for t in range(n_bars):
            base = base * np.exp(rng.normal(0, 1e-3, n))
            deviation = 0.9 * deviation + reverting * rng.normal(0, 1e-2, n)
            close[t] = base * np.exp(deviation)
        volume = rng.uniform(1e4, 1e6, size=(n_bars, n))
        panels.append(
            DayPanel(
                date=day, symbols=[f"S{i}" for i in range(n)], close=close, traded=np.ones((n_bars, n), dtype=bool),
                split_ratio=np.ones(n), vwap=close.copy(), volume=volume,
            )
        )
        day += dt.timedelta(days=1)
    return panels


def test_weights_are_dollar_neutral_and_capped():
    rng = np.random.default_rng(0)
    score, eligible = rng.normal(size=200), rng.random(200) > 0.2
    for mode in ("rank", "quantile"):
        config = PortfolioConfig(mode=mode, max_weight=0.01)
        w = dollar_neutral_weights(score, eligible, config, vol=rng.uniform(0.01, 0.05, 200))
        assert abs(w.sum()) < 1e-12 and np.abs(w).max() <= 0.01 + 1e-12
        assert (w[~eligible] == 0).all() and 0.5 < np.abs(w).sum() <= 1.0
        assert np.corrcoef(score[eligible], w[eligible])[0, 1] > 0.5
    assert dollar_neutral_weights(score, np.arange(200) < 5, PortfolioConfig()) is None


def test_baselines_are_causal_neutral_and_respect_overnight_setting():
    panels = market(n_bars=200)
    for name, make in BASELINES.items():
        strategy = make(1e6)
        for p in panels[:-1]:
            strategy.targets(p)
        last = panels[-1]
        check_causality(lambda: copy.deepcopy(strategy), last, bars=[10, 35, 125, 198])
        target = copy.deepcopy(strategy).targets(last)
        dollars = target * last.close
        # Neutral and fully sized when set; prices then drift a little between rebalances.
        assert np.abs(dollars.sum(axis=1)).max() < 0.01 * 1e6, name
        assert np.abs(dollars).sum(axis=1).max() <= 1.02 * 1e6, name
        assert np.abs(dollars).sum() > 0, name
        assert (np.abs(target[-1]).sum() == 0) == strategy.config.flat_overnight, name


def test_reversal_profits_on_a_reverting_market_and_momentum_loses():
    panels = market(n_days=40, reverting=1.0)
    free = SimConfig(cost_bps=0)
    reversal = sum(simulate(panels, BASELINES["intraday_reversal_5"](1e6), free).pnl)
    momentum = sum(simulate(panels, BASELINES["intraday_momentum_30"](1e6), free).pnl)
    assert reversal > 0 > momentum


def test_split_adjusts_history_and_carried_shares():
    panels = market(n_days=25)
    plain = BASELINES["daily_reversal_1"](1e6)
    split = BASELINES["daily_reversal_1"](1e6)
    targets_plain, targets_split = [], []
    for i, p in enumerate(panels):
        q = copy.deepcopy(p)
        if i >= 23:  # symbol 0 splits 2:1 before day 23
            q.close[:, 0] /= 2
            q.vwap[:, 0] /= 2
            q.volume[:, 0] *= 2
        if i == 23:
            q.split_ratio[0] = 2.0
        targets_plain.append(plain.targets(p))
        targets_split.append(split.targets(q))
    # Same dollars held either way: twice the shares at half the price.
    np.testing.assert_allclose(targets_split[24][:, 0], 2 * targets_plain[24][:, 0], rtol=1e-9)
    np.testing.assert_allclose(targets_split[24][:, 1:], targets_plain[24][:, 1:], rtol=1e-9)


def test_beta_neutral_sizing_zeroes_net_beta_and_is_off_by_default():
    rng = np.random.default_rng(1)
    n = 200
    score = rng.normal(size=n)
    eligible = np.ones(n, dtype=bool)
    # Stocks the model likes have higher beta, so the plain book is net long the market.
    beta = 1.0 + 0.25 * score + rng.normal(0, 0.05, n)
    plain = dollar_neutral_weights(score, eligible, PortfolioConfig(mode="quantile", quantile=0.2), beta=beta)
    neutral = dollar_neutral_weights(score, eligible, PortfolioConfig(mode="quantile", quantile=0.2, beta_neutral=True), beta=beta)
    assert abs(plain.sum()) < 1e-9 and (plain * beta).sum() > 0.05
    assert abs((neutral * beta).sum()) < 1e-6 * 100
    assert neutral.sum() < 0 and np.abs(neutral).sum() > 0.95   # shorts get more dollars, gross about unchanged
    off = dollar_neutral_weights(score, eligible, PortfolioConfig(mode="quantile", quantile=0.2, beta_neutral=True))
    np.testing.assert_array_equal(off, plain)   # without betas nothing changes
    limited = dollar_neutral_weights(score, eligible, PortfolioConfig(mode="quantile", quantile=0.2, beta_neutral=True, beta_scale_limit=0.01), beta=beta)
    assert np.abs(limited - plain).max() < 0.011 * np.abs(plain).max() * 2
