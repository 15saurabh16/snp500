"""Neural forecast models: an MLP on the tabular features, and sequence encoders over each stock's
daily history, optionally with attention across the stocks trading at the same moment."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from snp500.features import FEATURES, SEQUENCE_CHANNELS, SEQUENCE_DAYS
from snp500.models import information_coefficient


@dataclass
class DeepConfig:
    # "mlp" and "resmlp" (residual blocks with layer normalisation) use the tabular features only; "gru" and "transformer" add the daily history.
    encoder: str = "mlp"
    blocks: int = 2
    inputs: int = 0  # width of the feature matrix; 0 = the 61 standard features
    cross_attention: bool = False
    hidden: int = 128
    dropout: float = 0.2
    # Dataset label columns the network is trained on, and which of them is the trading score.
    targets: tuple[int, ...] = (2, 3)
    output: int = 0
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 12
    groups_per_batch: int = 32
    seeds: int = 3
    # "mse", "huber", "pairwise", "pairwise_gap", "pairwise_gap_ivol", "tail_class", "quantile_class", "rank_corr" or
    # "tail_weighted". The pairwise, rank_corr and tail_weighted losses keep the second target's squared error as an
    # auxiliary term, so only the trading head's loss changes. "outputs" overrides the head width (0 = one per target).
    loss: str = "mse"
    outputs: int = 0
    tail_fraction: float = 0.1
    tail_weight: float = 4.0


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _tail_labels(y: np.ndarray, fraction: float):
    """Per cross-section (rows of `y`, NaN = unknown): valid, rank from the bottom, number valid, bottom and top tails."""
    valid = np.isfinite(y)
    rank = np.where(valid, y, np.inf).argsort(axis=1).argsort(axis=1)
    n = valid.sum(axis=1, keepdims=True)
    k = np.maximum((n * fraction).astype(int), 1)
    return valid, rank, n, valid & (rank < k), valid & (rank >= n - k)


def _inverse_vol(vol: np.ndarray) -> np.ndarray:
    """1 / volatility, unknown values at the section's median, scaled to mean 1 within each cross-section."""
    with np.errstate(invalid="ignore", divide="ignore"):
        inverse = np.where(np.isfinite(vol) & (vol > 0), 1.0 / vol, np.nan)
    median = np.nanmedian(np.where(np.isfinite(inverse), inverse, np.nan), axis=1, keepdims=True)
    filled = np.where(np.isfinite(inverse), inverse, np.where(np.isfinite(median), median, 1.0))
    return (filled / np.maximum(np.nanmean(filled, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def training_loss(
    config: DeepConfig, prediction: torch.Tensor, z: np.ndarray, device: torch.device, vol: np.ndarray | None = None
) -> torch.Tensor:
    """`prediction` (B, S, T), the labels `z` (B, S, all label columns, NaN where unknown) and, for the
    inverse-volatility loss, each stock's trailing volatility `vol` (B, S)."""
    y = torch.from_numpy(z[..., list(config.targets)]).to(device)
    known = torch.isfinite(y)
    valid, rank, n, bottom, top = _tail_labels(z[..., config.targets[0]], config.tail_fraction)
    as_tensor = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)
    valid_t, top_t, bottom_t = as_tensor(valid), as_tensor(top), as_tensor(bottom)
    if config.loss == "quantile_class":
        # Five equal-count buckets of the label within each cross-section; the trading score is p(top) - p(bottom).
        bucket = as_tensor(np.minimum((rank * 5 / np.maximum(n, 1)).astype(np.int64), 4))
        ce = F.cross_entropy(prediction.reshape(-1, prediction.shape[-1]), bucket.reshape(-1), reduction="none").reshape(bucket.shape)
        return (ce * valid_t).sum() / valid_t.sum()
    if config.loss == "tail_class":
        # Output 0 is the top-tail logit, output 1 the bottom-tail logit; the trading score is their difference.
        top_loss = F.binary_cross_entropy_with_logits(prediction[..., 0], top_t.float(), reduction="none")
        bottom_loss = F.binary_cross_entropy_with_logits(prediction[..., 1], bottom_t.float(), reduction="none")
        return ((top_loss + bottom_loss) * valid_t).sum() / valid_t.sum()
    squared = (prediction - torch.nan_to_num(y)) ** 2 * known
    if config.loss == "mse":
        return squared.sum() / known.sum()
    if config.loss == "huber":
        return (F.huber_loss(prediction, torch.nan_to_num(y), reduction="none", delta=1.0) * known).sum() / known.sum()
    score = prediction[..., 0]
    auxiliary = squared[..., 1:].sum() / known[..., 1:].sum() if len(config.targets) > 1 else score.sum() * 0.0
    if config.loss in ("pairwise", "pairwise_gap", "pairwise_gap_ivol"):
        # Top tail above everything outside it, bottom tail below everything outside it.
        diff = score[:, :, None] - score[:, None, :]
        above = (top_t[:, :, None] & (valid_t & ~top_t)[:, None, :]).float()
        below = (bottom_t[:, :, None] & (valid_t & ~bottom_t)[:, None, :]).float()
        if config.loss != "pairwise":
            # Pairs count in proportion to the gap between the two labels (standardised returns)...
            label = torch.nan_to_num(y[..., 0])
            gap = (label[:, :, None] - label[:, None, :]).abs()
            above, below = above * gap, below * gap
        if config.loss == "pairwise_gap_ivol":
            # ...and to the tail stock's inverse volatility, like the book's own weights.
            inverse = as_tensor(_inverse_vol(vol))
            above, below = above * inverse[:, :, None], below * inverse[:, :, None]
        tail = (F.softplus(-diff) * above).sum() / above.sum() + (F.softplus(diff) * below).sum() / below.sum()
        return tail + auxiliary
    if config.loss == "rank_corr":
        # Negative correlation between the score and the label's centred within-section rank, averaged over sections.
        target = np.where(valid, rank / np.maximum(n - 1, 1) - 0.5, 0.0).astype(np.float32)
        target_t, count = as_tensor(target), valid_t.sum(dim=1)
        centred = (score - (score * valid_t).sum(dim=1, keepdim=True) / count[:, None]) * valid_t
        corr = (centred * target_t).sum(dim=1) / torch.sqrt((centred**2).sum(dim=1) * (target_t**2).sum(dim=1) + 1e-8)
        return -(corr * (count >= 20)).sum() / (count >= 20).sum() + auxiliary
    if config.loss == "tail_weighted":
        weight = 1.0 + config.tail_weight * (top_t | bottom_t)
        return (weight * squared[..., 0]).sum() / (weight * known[..., 0]).sum() + auxiliary
    raise ValueError(f"unknown loss {config.loss!r}")


class _TCN(nn.Module):
    """Dilated causal convolutions (kernel 3, dilations 1 to 16, receptive field 63 days) over the history; returns the last step."""

    def __init__(self, channels_in: int, channels: int, dropout: float, levels: int = 5, kernel: int = 3):
        super().__init__()
        self.kernel = kernel
        self.convs = nn.ModuleList([nn.Conv1d(channels_in if i == 0 else channels, channels, kernel, dilation=2**i) for i in range(levels)])
        self.skips = nn.ModuleList([nn.Conv1d(channels_in, channels, 1) if i == 0 else nn.Identity() for i in range(levels)])
        self.drop = nn.Dropout(dropout)

    def forward(self, x):  # x: (N, C, L)
        for i, (conv, skip) in enumerate(zip(self.convs, self.skips)):
            y = conv(F.pad(x, ((self.kernel - 1) * 2**i, 0)))
            x = skip(x) + self.drop(F.gelu(y))
        return x[..., -1]


class _ResBlock(nn.Module):
    def __init__(self, h: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * h, h), nn.Dropout(dropout))

    def forward(self, x):
        return x + self.ff(self.norm(x))


class Net(nn.Module):
    """Input is one or more cross-sections: x (B, S, F), sequence (B, S, L, C), mask (B, S)."""

    def __init__(self, config: DeepConfig):
        super().__init__()
        h = config.hidden
        self.config = config
        width = config.inputs or len(FEATURES)
        if config.encoder == "gru":
            self.sequence = nn.GRU(len(SEQUENCE_CHANNELS), h // 2, num_layers=2, batch_first=True, dropout=config.dropout)
            width += h // 2
        elif config.encoder == "tcn":
            self.sequence = _TCN(len(SEQUENCE_CHANNELS), h // 4, config.dropout)
            width += h // 4
        elif config.encoder == "transformer":
            self.embed = nn.Linear(len(SEQUENCE_CHANNELS), h // 2)
            self.position = nn.Parameter(torch.zeros(SEQUENCE_DAYS, h // 2))
            layer = nn.TransformerEncoderLayer(h // 2, 4, h, config.dropout, batch_first=True, norm_first=True)
            self.sequence = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
            width += h // 2
        if config.encoder == "resmlp":
            self.body = nn.Sequential(nn.Linear(width, h), *[_ResBlock(h, config.dropout) for _ in range(config.blocks)], nn.LayerNorm(h))
        else:
            self.body = nn.Sequential(
                nn.Linear(width, 2 * h), nn.GELU(), nn.Dropout(config.dropout),
                nn.Linear(2 * h, h), nn.GELU(), nn.Dropout(config.dropout),
            )
        if config.cross_attention:
            self.across = nn.TransformerEncoderLayer(h, 4, 2 * h, config.dropout, batch_first=True, norm_first=True)
        self.head = nn.Linear(h, config.outputs or len(config.targets))

    def forward(self, x, sequence=None, mask=None):
        b, s, _ = x.shape
        parts = [x]
        if self.config.encoder in ("gru", "transformer", "tcn"):
            flat = sequence.reshape(b * s, SEQUENCE_DAYS, -1)
            if self.config.encoder == "tcn":
                encoded = self.sequence(flat.transpose(1, 2))
            elif self.config.encoder == "gru":
                encoded = self.sequence(flat)[0][:, -1]
            else:
                encoded = self.sequence(self.embed(flat) + self.position)[:, -1]
            parts.append(encoded.reshape(b, s, -1))
        hidden = self.body(torch.cat(parts, dim=-1))
        if self.config.cross_attention:
            hidden = self.across(hidden, src_key_padding_mask=None if mask is None else ~mask)
        return self.head(hidden)


def to_groups(data: dict[str, np.ndarray], with_sequence: bool) -> dict[str, np.ndarray]:
    """Pad each (date, bar) cross-section to a common width so a batch is a stack of them."""
    key = data["date"].astype(np.int64) * 1000 + data["bar"]
    order = np.argsort(key, kind="stable")
    ids, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    width = int(counts.max())
    slot = np.arange(len(key)) - np.repeat(starts, counts)
    group = np.repeat(np.arange(len(ids)), counts)
    out = {"mask": np.zeros((len(ids), width), dtype=bool), "ids": ids}
    out["mask"][group, slot] = True
    for name in ("x", "z", "excess") + (("vol",) if "vol" in data else ()):
        values = data[name][order]
        if values.ndim == 1:
            values = values[:, None]
        padded = np.full((len(ids), width, values.shape[1]), 0.0 if name == "x" else np.nan, dtype=np.float32)
        padded[group, slot] = values
        out[name] = padded
    if with_sequence:
        padded = np.zeros((len(ids), width, SEQUENCE_DAYS, len(SEQUENCE_CHANNELS)), dtype=np.float16)
        padded[group, slot] = data["sequence"][order]
        out["sequence"] = padded
    return out


class GroupStore:
    """Cross-sections read on demand from the per-year files of a dataset built with histories for
    every decision time. Features and labels are held in memory; the 60-day histories (about 1 KB a
    row) are memory-mapped, so training on every decision time needs only a few batches in memory."""

    def __init__(self, data_dir: Path, years: list[int], last_date: int | None = None):
        data_dir = Path(data_dir)
        self.years: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int, int]] = []  # (year position, first row, rows)
        ids = []
        for position, year in enumerate(years):
            p = np.load(data_dir / f"{year}.npz")
            if not ("sequences_all" in p.files and bool(p["sequences_all"])):
                raise ValueError(f"{year}: dataset has histories for the daily rows only")
            key = p["date"].astype(np.int64) * 1000 + p["bar"]
            if (np.diff(key) < 0).any():
                raise ValueError(f"{year}: rows are not in time order")
            unique, starts, counts = np.unique(key, return_index=True, return_counts=True)
            keep = np.ones(len(unique), dtype=bool) if last_date is None else unique // 1000 <= last_date
            self.years.append(
                {"x": p["x"], "z": p["z"], "sequence": np.load(data_dir / f"{year}_sequences.npy", mmap_mode="r")}
            )
            self.index += [(position, int(a), int(b)) for a, b in zip(starts[keep], counts[keep])]
            ids.append(unique[keep])
        self.ids = np.concatenate(ids)

    def __len__(self) -> int:
        return len(self.index)

    def batch(self, index: np.ndarray) -> dict[str, np.ndarray]:
        entries = [self.index[i] for i in index]
        width = max(count for _, _, count in entries)
        first = self.years[entries[0][0]]
        x = np.zeros((len(entries), width, first["x"].shape[1]), dtype=np.float32)
        z = np.full((len(entries), width, first["z"].shape[1]), np.nan, dtype=np.float32)
        sequence = np.zeros((len(entries), width, *first["sequence"].shape[1:]), dtype=np.float16)
        mask = np.zeros((len(entries), width), dtype=bool)
        for row, (position, start, count) in enumerate(entries):
            data, rows = self.years[position], slice(start, start + count)
            x[row, :count], z[row, :count], sequence[row, :count] = data["x"][rows], data["z"][rows], data["sequence"][rows]
            mask[row, :count] = True
        return {"x": x, "z": z, "sequence": sequence, "mask": mask}


class DeepModel:
    def __init__(self, config: DeepConfig):
        self.config = config
        self.nets: list[Net] = []
        self.best_epoch = 0
        self.device = _device()

    @property
    def uses_sequence(self) -> bool:
        return self.config.encoder in ("gru", "transformer", "tcn")

    def _batch(self, groups: dict, index: np.ndarray):
        x = torch.from_numpy(groups["x"][index]).to(self.device)
        mask = torch.from_numpy(groups["mask"][index]).to(self.device)
        sequence = None
        if self.uses_sequence:
            sequence = torch.from_numpy(groups["sequence"][index].astype(np.float32)).to(self.device)
        return x, sequence, mask

    def _train_batch(self, train, index: np.ndarray) -> dict[str, np.ndarray]:
        if hasattr(train, "batch"):
            return train.batch(index)
        batch = {"x": train["x"][index], "z": train["z"][index], "mask": train["mask"][index]}
        if "vol" in train:
            batch["vol"] = train["vol"][index][..., 0]
        if self.uses_sequence:
            batch["sequence"] = train["sequence"][index]
        return batch

    def _tensors(self, batch: dict[str, np.ndarray]):
        x = torch.from_numpy(batch["x"]).to(self.device)
        mask = torch.from_numpy(batch["mask"]).to(self.device)
        sequence = None
        if self.uses_sequence:
            sequence = torch.from_numpy(batch["sequence"].astype(np.float32)).to(self.device)
        return x, sequence, mask

    def _predict_groups(self, net: Net, groups: dict) -> np.ndarray:
        net.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(groups["ids"]), 64):
                index = np.arange(i, min(i + 64, len(groups["ids"])))
                out.append(self._trading_score(net(*self._batch(groups, index))).cpu().numpy())
        return np.concatenate(out)

    def _trading_score(self, output: torch.Tensor) -> torch.Tensor:
        if self.config.loss == "tail_class":
            return output[..., 0] - output[..., 1]
        if self.config.loss == "quantile_class":
            p = torch.softmax(output, dim=-1)
            return p[..., 4] - p[..., 0]
        return output[..., self.config.output]

    def _score(self, prediction: np.ndarray, groups: dict) -> float:
        mask = groups["mask"]
        ids = np.repeat(groups["ids"], mask.sum(axis=1))
        outcome = groups["excess"][..., self.config.targets[self.config.output]][mask]
        return information_coefficient(prediction[mask], outcome, ids)[0]

    def fit(
        self, train, valid: dict | None = None, fixed_epochs: int | None = None,
        verbose: bool = False, checkpoint: Path | None = None,
    ) -> DeepModel:
        """`train` is padded cross-sections (a dict) or a `GroupStore`. With `valid`, each seed keeps
        its best epoch by validation IC. With `fixed_epochs`, it trains for exactly that many and
        nothing is held out. With `checkpoint`, the model is saved after every seed."""
        c = self.config
        n_groups = len(train) if hasattr(train, "batch") else len(train["ids"])
        epochs = fixed_epochs or c.epochs
        best_epochs = []
        self.best_epochs = best_epochs
        started = time.time()
        for seed in range(c.seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = Net(c).to(self.device)
            optimizer = torch.optim.AdamW(net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
            steps = epochs * int(np.ceil(n_groups / c.groups_per_batch))
            schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=c.lr, total_steps=steps)
            best = (-np.inf, None, 0)
            for epoch in range(1, epochs + 1):
                net.train()
                order = rng.permutation(n_groups)
                total_loss, n_steps = 0.0, 0
                for i in range(0, len(order), c.groups_per_batch):
                    index = np.sort(order[i : i + c.groups_per_batch])
                    batch = self._train_batch(train, index)
                    prediction = net(*self._tensors(batch))
                    loss = training_loss(c, prediction, batch["z"], self.device, batch.get("vol"))
                    total_loss, n_steps = total_loss + float(loss.detach()), n_steps + 1
                    if verbose and n_steps % 200 == 0:
                        print(f"  seed {seed} epoch {epoch} step {n_steps} loss {total_loss / n_steps:.4f} "
                              f"elapsed {(time.time() - started) / 60:.1f} min", flush=True)
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    optimizer.step()
                    schedule.step()
                score = float("nan")
                if valid is not None:
                    score = self._score(self._predict_groups(net, valid), valid)
                    if score > best[0]:
                        best = (score, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, epoch)
                if verbose:
                    print(f"seed {seed} epoch {epoch}/{epochs} train loss {total_loss / n_steps:.4f} "
                          f"valid IC {score:+.4f} elapsed {(time.time() - started) / 60:.1f} min", flush=True)
            if valid is not None:
                net.load_state_dict(best[1])
                best_epochs.append(best[2])
            self.nets.append(net.eval())
            self.best_epoch = int(round(np.mean(best_epochs))) if best_epochs else epochs
            if checkpoint is not None:
                self.save(checkpoint)
        return self

    def predict_groups(self, groups: dict) -> np.ndarray:
        """Seed-averaged prediction for padded cross-sections, shape (groups, width)."""
        return np.mean([self._predict_groups(net, groups) for net in self.nets], axis=0)

    def predict(self, x: np.ndarray, sequence: np.ndarray | None = None) -> np.ndarray:
        """Scores for a single cross-section: x (S, F), sequence (S, L, C)."""
        groups = {"x": x[None].astype(np.float32), "mask": np.ones((1, x.shape[0]), dtype=bool), "ids": np.zeros(1)}
        if self.uses_sequence:
            groups["sequence"] = sequence[None]
        return self.predict_groups(groups)[0]

    def save(self, path: Path) -> None:
        torch.save(
            {
                "config": asdict(self.config),
                "states": [{k: v.cpu() for k, v in net.state_dict().items()} for net in self.nets],
                "features": FEATURES,
                "best_epoch": self.best_epoch,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> DeepModel:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload["features"] != FEATURES:
            raise ValueError(f"{path} was trained on a different feature list")
        config = DeepConfig(**{**payload["config"], "targets": tuple(payload["config"]["targets"])})
        model = cls(config)
        model.best_epoch = payload["best_epoch"]
        for state in payload["states"]:
            net = Net(config)
            net.load_state_dict(state)
            model.nets.append(net.to(model.device).eval())
        return model
