"""Turn per-stock scores into a dollar-neutral book. Shared by every model and baseline."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PortfolioConfig:
    # "rank": weight proportional to centred rank. "quantile": equal weight in the top and bottom tails.
    mode: str = "rank"
    quantile: float = 0.2
    inverse_vol: bool = True
    max_weight: float = 0.02
    min_names: int = 20
    # Rescale the two sides so the book's net market beta is about zero. Dollars on the two sides then differ.
    beta_neutral: bool = False
    beta_scale_limit: float = 0.5


def dollar_neutral_weights(
    score: np.ndarray, eligible: np.ndarray, config: PortfolioConfig, vol: np.ndarray | None = None, beta: np.ndarray | None = None
) -> np.ndarray | None:
    """Weights with longs summing to +0.5 and shorts to -0.5 (less if the cap binds).

    Higher score means more long. Returns None when too few names are eligible.
    """
    ok = eligible & np.isfinite(score)
    if ok.sum() < config.min_names:
        return None
    ranks = np.argsort(np.argsort(score[ok])).astype(float)
    centred = ranks - ranks.mean()
    if config.mode == "quantile":
        k = max(int(ok.sum() * config.quantile), 1)
        raw = np.where(ranks >= ok.sum() - k, 1.0, np.where(ranks < k, -1.0, 0.0))
    else:
        raw = centred
    if config.inverse_vol and vol is not None:
        v = vol[ok]
        v = np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v[np.isfinite(v) & (v > 0)]) if np.isfinite(v).any() else 1.0)
        raw = raw / v

    long, short = np.clip(raw, 0, None), np.clip(-raw, 0, None)
    if long.sum() == 0 or short.sum() == 0:
        return None
    long = np.minimum(0.5 * long / long.sum(), config.max_weight)
    short = np.minimum(0.5 * short / short.sum(), config.max_weight)
    # Capping can leave the sides unequal; shrink the larger one to keep the book dollar neutral.
    side = min(long.sum(), short.sum())
    weights = np.zeros(score.shape[0])
    weights[ok] = long * side / long.sum() - short * side / short.sum()
    if config.beta_neutral and beta is not None:
        weights = beta_neutralise(weights, beta, config.beta_scale_limit)
    return weights


def beta_neutralise(weights: np.ndarray, beta: np.ndarray, limit: float) -> np.ndarray:
    """Scale the long side by a and the short side by 2 - a so that a x (long beta) = (2 - a) x (short beta).

    `a` is kept within 1 +/- limit. A stock with an unknown beta is treated as market-like (beta 1).
    """
    b = np.where(np.isfinite(beta), beta, 1.0)
    longs, shorts = weights > 0, weights < 0
    long_beta = (weights[longs] * b[longs]).sum() / weights[longs].sum()
    short_beta = (-weights[shorts] * b[shorts]).sum() / (-weights[shorts]).sum()
    total = long_beta + short_beta
    if total <= 0.1:
        return weights
    scale = float(np.clip(2 * short_beta / total, 1 - limit, 1 + limit))
    out = weights.copy()
    out[longs] *= scale
    out[shorts] *= 2 - scale
    return out
