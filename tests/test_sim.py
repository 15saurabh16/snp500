import datetime as dt

import numpy as np
import polars as pl
import pytest

from snp500.data import BarStore, DayPanel
from snp500.ingest import ingest
from snp500.metrics import compute_metrics, max_drawdown
from snp500.sim import SimConfig, simulate
from snp500.splits import detect_splits
from snp500.strategies import DoNothing, Oracle, RandomLongShort, check_causality


def panel(date, closes, split_ratio=None):
    close = np.asarray(closes, dtype=float)
    if close.ndim == 1:
        close = close[:, None]
    n = close.shape[1]
    return DayPanel(
        date=date,
        symbols=[f"S{i}" for i in range(n)],
        close=close,
        traded=np.ones_like(close, dtype=bool),
        split_ratio=np.ones(n) if split_ratio is None else np.asarray(split_ratio, dtype=float),
    )


class Fixed:
    def __init__(self, by_date):
        self.by_date = by_date

    def targets(self, p):
        return np.asarray(self.by_date[p.date], dtype=float).reshape(p.close.shape)


D1, D2 = dt.date(2025, 3, 3), dt.date(2025, 3, 4)


def random_walk_panels(n_days=6, n_bars=60, n=20, seed=1):
    rng = np.random.default_rng(seed)
    price = np.full(n, 100.0)
    out = []
    for d in range(n_days):
        steps = np.exp(rng.normal(0, 5e-4, size=(n_bars, n)).cumsum(axis=0))
        out.append(panel(dt.date(2025, 3, 3) + dt.timedelta(days=d), price * steps))
        price = out[-1].close[-1]
    return out


def test_do_nothing_is_exactly_zero():
    result = simulate(random_walk_panels(), DoNothing())
    metrics = compute_metrics(result, capital=1e6)
    assert all(v == 0 for v in result.pnl + result.costs + result.gross_exposure)
    assert metrics["pnl"] == 0 and metrics["sharpe_daily"] == 0 and metrics["calmar"] == 0


def test_fill_is_at_close_of_next_bar_with_cost():
    # Decide 10 shares at bar 0 -> bought at bar 1's close (101). Forced flat at the last close (103).
    p = panel(D1, [100, 101, 102, 104, 103])
    result = simulate([p], Fixed({D1: [10, 10, 10, 10, 10]}), SimConfig(cost_bps=1.0))
    cost = 1e-4 * (10 * 101 + 10 * 103)
    assert result.costs[0] == pytest.approx(cost)
    assert result.pnl[0] == pytest.approx(10 * (103 - 101) - cost)
    assert result.end_gross_exposure[0] == 0


def test_last_target_of_day_fills_at_next_days_first_close():
    p1, p2 = panel(D1, [100, 100, 100]), panel(D2, [110, 120, 120, 120])
    result = simulate([p1, p2], Fixed({D1: [0, 0, 5], D2: [5, 5, 5, 5]}), SimConfig(cost_bps=0))
    # Bought at 110 (D2 bar 0), so the overnight gap earns nothing; then +10 a share to 120.
    assert result.pnl == pytest.approx([0.0, 50.0])


def test_overnight_position_earns_the_gap():
    p1, p2 = panel(D1, [100, 100, 100, 100]), panel(D2, [110, 110, 110])
    result = simulate([p1, p2], Fixed({D1: [5, 5, 5, 5], D2: [5, 5, 5]}), SimConfig(cost_bps=0))
    assert result.pnl == pytest.approx([0.0, 50.0])


def test_split_does_not_create_pnl():
    # 2:1 split overnight: price 100 -> 50, 5 shares -> 10 shares.
    p1, p2 = panel(D1, [100, 100, 100, 100]), panel(D2, [50, 51, 51], split_ratio=[2.0])
    result = simulate([p1, p2], Fixed({D1: [5, 5, 5, 5], D2: [10, 10, 10]}), SimConfig(cost_bps=0))
    assert result.traded_notional[1] == pytest.approx(10 * 51)  # only the forced exit trades
    assert result.pnl == pytest.approx([0.0, 10.0])


def test_flatten_schedule():
    panels = random_walk_panels(n_days=6)
    result = simulate(panels, Fixed({p.date: np.ones_like(p.close) for p in panels}), SimConfig(flatten_every=2))
    flat = [e == 0 for e in result.end_gross_exposure]
    assert flat == [False, True, False, True, False, True]


def test_random_loses_about_its_costs_and_oracle_wins():
    panels = random_walk_panels(n_days=40, n_bars=120, n=50)
    rand = simulate(panels, RandomLongShort(1e6, hold_bars=10))
    assert sum(rand.costs) > 0
    assert abs(sum(rand.pnl) + sum(rand.costs)) < 3 * sum(rand.costs)
    oracle = compute_metrics(simulate(panels, Oracle(1e6, horizon=10)), 1e6)
    assert oracle["pnl"] > 0 and oracle["sharpe_daily"] > 1


def test_causality_check_catches_lookahead():
    p = random_walk_panels(n_days=1, n_bars=90)[0]
    check_causality(lambda: RandomLongShort(1e6, hold_bars=10, seed=3), p, bars=[5, 40, 80])
    with pytest.raises(AssertionError):
        check_causality(lambda: Oracle(1e6, horizon=10), p, bars=[5, 40])


def test_metrics_match_brief_definitions():
    pnl = np.array([100.0, -50.0, -150.0, 300.0])
    assert max_drawdown(pnl) == 200.0
    from snp500.sim import SimResult

    result = SimResult(pnl=list(pnl), costs=[0] * 4, traded_notional=[0] * 4, gross_exposure=[1000.0] * 4)
    m = compute_metrics(result, capital=5000.0)
    assert m["sharpe_daily"] == pytest.approx(pnl.mean() / pnl.std(ddof=1))
    assert m["calmar"] == pytest.approx(pnl.mean() * 252 / 200.0)
    assert m["return_on_exposure"] == pytest.approx(0.2)
    assert m["return_on_capital"] == pytest.approx(0.04)


def test_split_detection():
    def history(symbol, split_day_volume):
        days = [dt.date(2020, 8, 3) + dt.timedelta(days=i) for i in range(12) if i % 7 < 5]
        rows = [(symbol, d, 500.0, 500.0, 1e9) for d in days[:-1]]
        return rows + [(symbol, days[-1], 125.0, 126.0, split_day_volume)]

    rows = history("SPLIT", 1.2e9) + history("CRASH", 2e10)
    # Same ticker returning after months away: a different company, not a split.
    rows += [("GONE", dt.date(2020, 12, 1), 125.0, 126.0, 1e9)] + history("GONE", 1e9)[:-1]
    daily = pl.DataFrame(rows, schema=["symbol", "date", "first_price", "last_price", "dollar_volume"], orient="row")
    assert detect_splits(daily).rows() == [("SPLIT", dt.date(2020, 8, 14), 4.0)]


def _raw_file(path, symbol, days):
    rows = []
    for day, price in days:
        for hour, minute in [(8, 0), (9, 30), (9, 32), (15, 59), (16, 5)]:
            start = dt.datetime(day.year, day.month, day.day, hour, minute)
            rows.append((symbol, day, start, start + dt.timedelta(minutes=1), price, price, price, price, price, 100, 1))
    cols = ["symbol", "date", "start_ts", "end_ts", "open", "high", "low", "close", "vwap", "volume", "trade_count"]
    pl.DataFrame(rows, schema=cols, orient="row").with_columns(
        pl.col("start_ts", "end_ts").dt.replace_time_zone("America/New_York")
    ).write_parquet(path)


def test_ingest_quarantines_holdout_and_panels_forward_fill(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    history = [(dt.date(2025, 12, d), 200.0) for d in (22, 23, 24, 26, 29, 30)]
    _raw_file(raw / "AAA.parquet", "AAA", history + [(dt.date(2025, 12, 31), 100.0), (dt.date(2026, 1, 2), 101.0)])
    _raw_file(raw / "BBB.parquet", "BBB", [(dt.date(2025, 12, 31), 10.0)])
    out = tmp_path / "out"
    ingest(raw, out)

    assert len(list((out / "bars").iterdir())) == 7
    assert [p.name for p in (out / "holdout" / "bars").iterdir()] == ["date=2026-01-02.parquet"]

    store = BarStore(out)
    with pytest.raises(PermissionError):
        store.dates(dt.date(2025, 1, 1), dt.date(2026, 1, 31))
    panels = list(store.panels(dt.date(2025, 1, 1), dt.date(2025, 12, 31)))
    assert store.symbols == ["AAA", "BBB"]
    first, second = panels[0], panels[-1]
    assert first.close.shape == (390, 2)  # pre-market and after-hours bars dropped
    assert np.isnan(first.close[:, 1]).all()  # BBB has not traded yet
    assert (first.close[:, 0] == 200.0).all() and first.traded[:, 0].sum() == 3
    assert second.split_ratio.tolist() == [2.0, 1.0]

    assert len(BarStore(out, allow_holdout=True).dates(dt.date(2025, 1, 1), dt.date(2026, 1, 31))) == 8


def test_position_in_a_name_that_stops_trading_is_closed_at_its_last_price():
    p1 = panel(D1, [[100, 50], [100, 50], [100, 50], [100, 50]])
    p2 = panel(D2, [[101, np.nan], [101, np.nan], [101, np.nan]])
    targets = {D1: [[0, 4]] * 4, D2: [[0, 4]] * 3}
    result = simulate([p1, p2], Fixed(targets), SimConfig(cost_bps=0))
    assert result.pnl == pytest.approx([0.0, 0.0])
    assert result.end_gross_exposure[1] == 0
