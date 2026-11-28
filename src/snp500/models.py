"""Forecast models and the adapter that turns one into a trading signal."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from snp500.data import DayPanel
from snp500.features import FEATURES, normalize, raw_features, sequence_features
from snp500.history import History


# Ranking features across fewer names than this is not meaningful.
MIN_CROSS_SECTION = 20


class Ridge:
    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef: np.ndarray | None = None
        self.intercept = 0.0

    def fit(self, x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> Ridge:
        """Weighted ridge regression; with no weights every row counts equally."""
        w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=np.float64)
        total = w.sum()
        step = 500_000
        mean = sum((x[i : i + step].astype(np.float64) * w[i : i + step, None]).sum(axis=0) for i in range(0, x.shape[0], step)) / total
        gram = np.zeros((x.shape[1], x.shape[1]))
        moment = np.zeros(x.shape[1])
        for i in range(0, x.shape[0], step):
            chunk = x[i : i + step].astype(np.float64) - mean
            weighted = chunk * w[i : i + step, None]
            gram += weighted.T @ chunk
            moment += weighted.T @ y[i : i + step]
        # alpha is per unit of weight, so the same value means the same shrinkage on any training size.
        self.coef = np.linalg.solve(gram + self.alpha * total * np.eye(x.shape[1]), moment)
        self.intercept = float((w * y).sum() / total - mean @ self.coef)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.coef + self.intercept

    def save(self, path: Path) -> None:
        payload = {"kind": "ridge", "alpha": self.alpha, "coef": self.coef.tolist(), "intercept": self.intercept, "features": FEATURES}
        Path(path).write_text(json.dumps(payload))


class Gbdt:
    def __init__(self, **params):
        self.params = {
            "objective": "regression", "learning_rate": 0.05, "num_leaves": 31, "min_data_in_leaf": 2000,
            "feature_fraction": 0.7, "bagging_fraction": 0.5, "bagging_freq": 1, "lambda_l2": 10.0,
            "verbose": -1, "seed": 0, **params,
        }
        self.booster = None

    def fit(self, x, y, x_valid=None, y_valid=None, rounds: int = 400, patience: int = 30, weight=None) -> Gbdt:
        import lightgbm as lgb

        train = lgb.Dataset(x, y, weight=weight, feature_name=FEATURES, free_raw_data=False)
        if x_valid is None:
            self.booster = lgb.train(self.params, train, num_boost_round=rounds)
        else:
            valid = lgb.Dataset(x_valid, y_valid, reference=train)
            self.booster = lgb.train(
                self.params, train, num_boost_round=rounds, valid_sets=[valid],
                callbacks=[lgb.early_stopping(patience, verbose=False)],
            )
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.booster.predict(x, num_iteration=self.booster.best_iteration or None)

    def save(self, path: Path) -> None:
        self.booster.save_model(str(path), num_iteration=self.booster.best_iteration or None)


class Blend:
    """Average of several models' predictions, each put on a common scale first."""

    def __init__(self, models: list):
        self.models = models

    @property
    def uses_sequence(self) -> bool:
        return any(getattr(m, "uses_sequence", False) for m in self.models)

    def predict(self, x: np.ndarray, sequence: np.ndarray | None = None) -> np.ndarray:
        total = np.zeros(x.shape[0])
        for model in self.models:
            p = model.predict(x, sequence) if getattr(model, "uses_sequence", False) else model.predict(x)
            spread = p.std()
            total += (p - p.mean()) / (spread if spread > 0 else 1.0)
        return total / len(self.models)


def load_model(path: Path | list):
    """A ridge (.json), GBDT (.txt) or neural (.pt) model file; a list of files loads a blend."""
    if isinstance(path, (list, tuple)):
        return Blend([load_model(p) for p in path])
    path = Path(path)
    if path.suffix == ".pt":
        from snp500.deep import DeepModel

        return DeepModel.load(path)
    import lightgbm as lgb

    if path.suffix == ".json":
        payload = json.loads(path.read_text())
        if payload["features"] != FEATURES:
            raise ValueError(f"{path} was trained on a different feature list")
        model = Ridge(payload["alpha"])
        model.coef, model.intercept = np.array(payload["coef"]), payload["intercept"]
        return model
    model = Gbdt()
    model.booster = lgb.Booster(model_file=str(path))
    if model.booster.feature_name() != FEATURES:
        raise ValueError(f"{path} was trained on a different feature list")
    return model


class ModelSignal:
    """Scores the liquid universe with a fitted model; NaN elsewhere."""

    def __init__(self, model, universe_size: int = 300):
        self.model = model
        self.universe_size = universe_size

    def __call__(self, panel: DayPanel, t: int, history: History) -> np.ndarray:
        members = history.universe(self.universe_size) & panel.traded[t]
        score = np.full(panel.close.shape[1], np.nan)
        if members.sum() >= MIN_CROSS_SECTION:
            x = normalize(raw_features(panel, t, history), members, t)
            if getattr(self.model, "uses_sequence", False):
                universe = history.universe(self.universe_size)
                score[members] = self.model.predict(x, sequence_features(panel, t, history, universe)[members])
            else:
                score[members] = self.model.predict(x)
        return score


def information_coefficient(prediction: np.ndarray, outcome: np.ndarray, groups: np.ndarray) -> tuple[float, float]:
    """Mean rank correlation between prediction and outcome within each group, and its t-statistic."""
    order = np.argsort(groups, kind="stable")
    prediction, outcome, groups = prediction[order], outcome[order], groups[order]
    bounds = np.flatnonzero(np.diff(groups)) + 1
    values = []
    for p, o in zip(np.split(prediction, bounds), np.split(outcome, bounds)):
        ok = np.isfinite(o) & np.isfinite(p)
        if ok.sum() >= 20:
            rp, ro = np.argsort(np.argsort(p[ok])), np.argsort(np.argsort(o[ok]))
            values.append(np.corrcoef(rp, ro)[0, 1])
    values = np.array(values)
    return float(values.mean()), float(values.mean() / values.std(ddof=1) * np.sqrt(len(values)))
