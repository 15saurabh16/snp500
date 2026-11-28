"""Features known at the close of bar t. The same code feeds training and live trading."""

from __future__ import annotations

import numpy as np

from snp500.data import DayPanel
from snp500.history import History

BARS_PER_DAY = 390

INTRADAY_LOOKBACKS = (1, 5, 15, 30, 60, 120)
DAILY_LOOKBACKS = (1, 2, 5, 10, 20, 60)
PCA_FACTORS = 5

INTRADAY = (
    [f"ret_{k}m" for k in INTRADAY_LOOKBACKS]
    + ["ret_since_open", "gap", "ret_since_prior_close", "vwap_deviation", "range_position"]
    + ["intraday_vol", "intraday_vol_vs_daily", "volume_surprise", "recent_volume_share", "trade_size"]
    + ["below_20d_high", "above_20d_low", "move_in_sigmas", "price", "first_30m_today", "residual_today"]
)
# Fixed for the whole day: they depend only on sessions before today.
DAILY = (
    [f"ret_{k}d" for k in DAILY_LOOKBACKS]
    + ["vol_20d", "vol_60d", "dollar_volume", "dollar_volume_trend"]
    + ["overnight_1d", "overnight_5d", "overnight_20d", "intraday_1d", "intraday_5d", "intraday_20d"]
    + ["last_30m_1d", "last_30m_5d", "first_30m_5d", "close_location_1d", "range_20d", "intraday_vol_20d"]
    + ["max_ret_20d", "min_ret_20d", "skew_20d", "illiquidity_20d"]
    + ["beta_60d", "idio_vol_60d", "residual_1d", "residual_5d", "residual_20d"]
    + ["pca_residual_1d", "pca_residual_5d", "momentum_120d", "momentum_250d_skip_20d"]
)
# Cross-sectional features: ranked across the universe at each decision time.
RANKED = INTRADAY + DAILY
# The same for every stock at a given time; left unranked so tree models can condition on them.
COMMON = ["time_of_day", "market_ret_30m", "market_ret_since_prior_close", "market_dispersion"]
FEATURES = RANKED + COMMON


def _pca_residuals(returns: np.ndarray) -> np.ndarray:
    """Returns left after removing the main common factors, in each stock's own standard deviations.

    `returns` is (days, n_symbols). Symbols with any missing day get NaN.
    """
    out = np.full(returns.shape, np.nan)
    complete = np.isfinite(returns).all(axis=0)
    if complete.sum() <= PCA_FACTORS + 1:
        return out
    r = returns[:, complete]
    scale = r.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    z = (r - r.mean(axis=0)) / scale
    _, _, vt = np.linalg.svd(z, full_matrices=False)
    factors = z @ vt[:PCA_FACTORS].T
    loadings, *_ = np.linalg.lstsq(factors, z, rcond=None)
    out[:, complete] = z - factors @ loadings
    return out


def daily_features(history: History) -> dict[str, np.ndarray]:
    """Features that depend only on completed sessions. Computed once a day and cached."""
    if "daily_features" in history.cache:
        return history.cache["daily_features"]
    n = history.close(1).shape[0]
    nan = np.full(n, np.nan)
    days = len(history)
    f: dict[str, np.ndarray] = {}
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        close = history.series("close", min(days, 252))
        open_ = history.series("open", min(days, 61))
        returns = close[1:] / close[:-1] - 1
        prior = close[-1]
        for k in DAILY_LOOKBACKS:
            f[f"ret_{k}d"] = prior / close[-(k + 1)] - 1 if days >= k + 1 else nan
        f["vol_20d"] = history.volatility(20)
        f["vol_60d"] = history.volatility(60) if days >= 61 else nan
        usual = history.median_dollar_volume(20)
        f["dollar_volume"] = usual
        f["dollar_volume_trend"] = history.median_dollar_volume(5) / usual

        recent_close = close[-open_.shape[0]:]
        overnight = open_[1:] / recent_close[:-1] - 1
        intraday = recent_close[1:] / open_[1:] - 1
        for k in (1, 5, 20):
            f[f"overnight_{k}d"] = overnight[-k:].sum(axis=0) if overnight.shape[0] >= k else nan
            f[f"intraday_{k}d"] = intraday[-k:].sum(axis=0) if intraday.shape[0] >= k else nan
        last_30m = history.series("last_30m_ret", min(days, 5))
        f["last_30m_1d"] = last_30m[-1]
        f["last_30m_5d"] = last_30m.mean(axis=0)
        f["first_30m_5d"] = history.series("first_30m_ret", min(days, 5)).mean(axis=0)
        high, low = history.series("high", min(days, 20)), history.series("low", min(days, 20))
        f["close_location_1d"] = np.where(high[-1] > low[-1], (prior - low[-1]) / (high[-1] - low[-1]), 0.5)
        f["range_20d"] = (high / low - 1).mean(axis=0)
        f["intraday_vol_20d"] = np.nanmean(history.series("intraday_vol", min(days, 20)), axis=0)

        last_20 = returns[-20:]
        f["max_ret_20d"] = last_20.max(axis=0)
        f["min_ret_20d"] = last_20.min(axis=0)
        centred = last_20 - last_20.mean(axis=0)
        f["skew_20d"] = (centred**3).mean(axis=0) / (centred**2).mean(axis=0) ** 1.5
        f["illiquidity_20d"] = (np.abs(last_20) / history.series("dollar_volume", min(days, 21))[-last_20.shape[0]:]).mean(axis=0)

        last_60 = returns[-60:]
        market = np.nanmean(last_60, axis=1)
        market_centred = market - market.mean()
        beta = (market_centred[:, None] * (last_60 - last_60.mean(axis=0))).sum(axis=0) / (market_centred**2).sum()
        residual = last_60 - beta * market[:, None]
        f["beta_60d"] = beta
        f["idio_vol_60d"] = residual.std(axis=0)
        for k in (1, 5, 20):
            f[f"residual_{k}d"] = residual[-k:].sum(axis=0) if residual.shape[0] >= k else nan
        pca = _pca_residuals(last_60) if last_60.shape[0] >= 30 else np.full(last_60.shape, np.nan)
        f["pca_residual_1d"] = pca[-1] if pca.shape[0] else nan
        f["pca_residual_5d"] = pca[-5:].sum(axis=0) if pca.shape[0] >= 5 else nan
        f["momentum_120d"] = prior / close[-121] - 1 if days >= 121 else nan
        f["momentum_250d_skip_20d"] = close[-21] / close[-251] - 1 if days >= 251 else nan
        f["_last_20_closes_max"] = np.nanmax(close[-20:], axis=0)
        f["_last_20_closes_min"] = np.nanmin(close[-20:], axis=0)
    history.cache["daily_features"] = f
    return f


def raw_features(panel: DayPanel, t: int, history: History) -> np.ndarray:
    """Unnormalised features, shape (n_symbols, len(RANKED)). NaN where not computable."""
    close = panel.close[: t + 1]
    now, n = close[-1], close.shape[1]
    prior = history.close(1)
    nan = np.full(n, np.nan)
    f = dict(daily_features(history))
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        for k in INTRADAY_LOOKBACKS:
            f[f"ret_{k}m"] = now / close[max(t - k, 0)] - 1
        f["ret_since_open"] = now / close[0] - 1
        f["gap"] = close[0] / prior - 1
        f["ret_since_prior_close"] = now / prior - 1

        volume = panel.volume[: t + 1]
        dollars = np.nan_to_num(panel.vwap[: t + 1]) * volume
        f["vwap_deviation"] = now / (dollars.sum(axis=0) / volume.sum(axis=0)) - 1
        low, high = np.nanmin(close, axis=0), np.nanmax(close, axis=0)
        f["range_position"] = np.where(high > low, (now - low) / (high - low), 0.5)

        intraday_vol = np.nanstd(np.diff(np.log(close), axis=0), axis=0) if t >= 5 else nan
        f["intraday_vol"] = intraday_vol
        f["intraday_vol_vs_daily"] = intraday_vol * np.sqrt(BARS_PER_DAY) / f["vol_20d"]
        f["volume_surprise"] = dollars.sum(axis=0) / (f["dollar_volume"] * (t + 1) / BARS_PER_DAY)
        f["recent_volume_share"] = dollars[-30:].sum(axis=0) / dollars.sum(axis=0)
        if panel.trade_count is not None:
            f["trade_size"] = dollars.sum(axis=0) / panel.trade_count[: t + 1].sum(axis=0)
        else:
            f["trade_size"] = nan
        f["below_20d_high"] = now / f["_last_20_closes_max"] - 1
        f["above_20d_low"] = now / f["_last_20_closes_min"] - 1
        f["move_in_sigmas"] = f["ret_since_prior_close"] / f["vol_20d"]
        f["price"] = now
        f["first_30m_today"] = close[min(t, 30)] / close[0] - 1
        f["residual_today"] = f["ret_since_prior_close"] - f["beta_60d"] * np.nanmean(f["ret_since_prior_close"])
    return np.column_stack([f[name] for name in RANKED])


def normalize(raw: np.ndarray, universe: np.ndarray, t: int) -> np.ndarray:
    """Model inputs for the universe rows, shape (universe.sum(), len(FEATURES)).

    Ranked features become cross-sectional ranks in [-0.5, 0.5], with 0 for missing values.
    """
    x = raw[universe]
    finite = np.isfinite(x)
    filled = np.where(finite, x, np.inf)
    ranks = np.argsort(np.argsort(filled, axis=0), axis=0).astype(float)
    counts = finite.sum(axis=0)
    ranked = np.where(finite, (ranks + 0.5) / np.maximum(counts, 1) - 0.5, 0.0)

    column = RANKED.index
    with np.errstate(invalid="ignore", all="ignore"):
        common = np.array(
            [
                t / BARS_PER_DAY,
                np.nanmean(x[:, column("ret_30m")]),
                np.nanmean(x[:, column("ret_since_prior_close")]),
                np.nanstd(x[:, column("ret_since_prior_close")]),
            ]
        )
    common = np.nan_to_num(common)
    return np.hstack([ranked, np.tile(common, (x.shape[0], 1))]).astype(np.float32)


SEQUENCE_DAYS = 60
SEQUENCE_CHANNELS = (
    "overnight_ret", "intraday_ret", "first_30m_ret", "last_30m_ret",
    "range", "close_location", "log_relative_volume", "intraday_vol",
)
SEQUENCE_CLIP = 5.0


def _day_channels(day: dict[str, np.ndarray], prev_close: np.ndarray, usual_volume: np.ndarray, volume_scale: float = 1.0) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        spread = day["high"] - day["low"]
        return np.stack(
            [
                day["open"] / prev_close - 1,
                day["close"] / day["open"] - 1,
                day["first_30m_ret"],
                day["last_30m_ret"],
                day["high"] / day["low"] - 1,
                np.where(spread > 0, (day["close"] - day["low"]) / spread, 0.5),
                np.log(day["dollar_volume"] * volume_scale / usual_volume),
                day["intraday_vol"],
            ]
        )


def sequence_features(panel: DayPanel, t: int, history: History, universe: np.ndarray) -> np.ndarray:
    """Daily history per stock for sequence models, shape (n_symbols, SEQUENCE_DAYS, channels).

    The last step is today so far (bars 0..t); earlier steps are completed sessions. Each channel
    is standardised across the universe within its day, clipped, with 0 for missing values.
    """
    from snp500.history import day_summary

    usual = history.median_dollar_volume(SEQUENCE_DAYS)
    if "sequence_past" not in history.cache:
        days = list(history.days)[-SEQUENCE_DAYS:]
        history.cache["sequence_past"] = np.stack(
            [_day_channels(day, before["close"], usual) for before, day in zip(days[:-1], days[1:])]
        )
    today = _day_channels(day_summary(panel, t), history.close(1), usual, volume_scale=BARS_PER_DAY / (t + 1))
    raw = np.concatenate([history.cache["sequence_past"], today[None]])  # (days, channels, symbols)
    if raw.shape[0] < SEQUENCE_DAYS:
        # Not enough history yet: the missing early days become zeros after standardising.
        raw = np.concatenate([np.full((SEQUENCE_DAYS - raw.shape[0], *raw.shape[1:]), np.nan), raw])
    inside = np.where(universe & np.isfinite(raw), raw, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        z = (raw - np.nanmean(inside, axis=2, keepdims=True)) / np.nanstd(inside, axis=2, keepdims=True)
    z = np.nan_to_num(np.clip(z, -SEQUENCE_CLIP, SEQUENCE_CLIP), nan=0.0, posinf=0.0, neginf=0.0)
    return z.transpose(2, 0, 1).astype(np.float32)
