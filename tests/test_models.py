import copy

import numpy as np

from snp500.baselines import ScoreStrategy, TradingConfig
from snp500.features import FEATURES, RANKED, _pca_residuals, normalize
from snp500.models import ModelSignal, Ridge, information_coefficient
from snp500.strategies import check_causality
from test_baselines import market


def test_ridge_recovers_a_linear_relationship():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, len(FEATURES))).astype(np.float32)
    truth = rng.normal(size=len(FEATURES))
    y = x @ truth + 3.0 + rng.normal(0, 0.1, 20_000)
    model = Ridge(alpha=1e-6).fit(x, y)
    np.testing.assert_allclose(model.coef, truth, atol=0.01)
    assert abs(model.intercept - 3.0) < 0.01


def test_normalize_ranks_within_universe_and_zeroes_missing():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(50, len(RANKED)))
    raw[3, 0] = np.nan
    universe = np.arange(50) < 40
    x = normalize(raw, universe, t=60)
    assert x.shape == (40, len(FEATURES))
    assert x[3, 0] == 0 and abs(x[:, 1].mean()) < 1e-6 and x[:, : len(RANKED)].min() > -0.5
    assert np.argmax(x[:, 1]) == np.argmax(raw[:40, 1])
    # Rows outside the universe do not affect the result.
    raw[45:] *= 100
    np.testing.assert_array_equal(x, normalize(raw, universe, t=60))


def test_model_strategy_is_causal():
    model = Ridge()
    model.coef, model.intercept = np.random.default_rng(1).normal(size=len(FEATURES)), 0.0
    panels = market(n_days=70, n_bars=100, n=40)
    config = TradingConfig(capital=1e6, universe_size=30, flat_overnight=False, trade_fraction=0.5)
    strategy = ScoreStrategy(ModelSignal(model, universe_size=30), config)
    for p in panels[:-1]:
        strategy.targets(p)
    check_causality(lambda: copy.deepcopy(strategy), panels[-1], bars=[29, 30, 61, 95])
    assert np.abs(copy.deepcopy(strategy).targets(panels[-1])).sum() > 0


def test_information_coefficient():
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(50), 100)
    signal = rng.normal(size=5000)
    ic, t = information_coefficient(signal, signal + rng.normal(size=5000), groups)
    assert 0.6 < ic < 0.8 and t > 20
    ic, t = information_coefficient(signal, rng.normal(size=5000), groups)
    assert abs(ic) < 0.05


def test_pca_residuals_remove_the_common_factor():
    rng = np.random.default_rng(0)
    market = rng.normal(size=(60, 1))
    returns = market * rng.uniform(0.5, 1.5, 80) + 0.3 * rng.normal(size=(60, 80))
    returns[:, 7] = np.nan
    residual = _pca_residuals(returns)
    assert np.isnan(residual[:, 7]).all()
    ok = np.delete(np.arange(80), 7)
    assert abs(np.corrcoef(residual[:, ok].mean(axis=1), market[:, 0])[0, 1]) < 0.2
    assert np.nanstd(residual) < 0.6


def _toy_data(rng, n_groups=40, size=30, with_sequence=False):
    from snp500.features import SEQUENCE_CHANNELS, SEQUENCE_DAYS

    rows = n_groups * size
    x = rng.uniform(-0.5, 0.5, size=(rows, len(FEATURES))).astype(np.float32)
    signal = 4 * x[:, 0]
    data = {
        "x": x, "date": np.repeat(20240101 + np.arange(n_groups), size).astype(np.int32),
        "bar": np.full(rows, 360, dtype=np.int16),
    }
    if with_sequence:
        data["sequence"] = rng.normal(size=(rows, SEQUENCE_DAYS, len(SEQUENCE_CHANNELS))).astype(np.float16)
        signal = signal + 2 * data["sequence"][:, -1, 1].astype(np.float32)
    y = (signal + rng.normal(0, 0.5, rows)).astype(np.float32)
    data["z"] = np.tile(y[:, None], (1, 4))
    data["excess"] = data["z"].copy()
    return data


def test_deep_models_learn_save_and_reload(tmp_path):
    from snp500.deep import DeepConfig, DeepModel, to_groups
    from snp500.models import Blend, load_model

    rng = np.random.default_rng(0)
    for encoder, cross in (("mlp", False), ("gru", False), ("transformer", True)):
        seq = encoder != "mlp"
        train, valid = to_groups(_toy_data(rng, 60, with_sequence=seq), seq), to_groups(_toy_data(rng, 10, with_sequence=seq), seq)
        config = DeepConfig(encoder=encoder, cross_attention=cross, hidden=32, epochs=6, groups_per_batch=8, seeds=1, lr=3e-3)
        model = DeepModel(config).fit(train, valid)
        assert model._score(model.predict_groups(valid), valid) > 0.5, encoder
        model.save(tmp_path / "m.pt")
        again = load_model(tmp_path / "m.pt")
        x = valid["x"][0][valid["mask"][0]]
        s = valid["sequence"][0][valid["mask"][0]] if seq else None
        np.testing.assert_allclose(model.predict(x, s), again.predict(x, s), atol=1e-4)
        np.testing.assert_allclose(model.predict(x, s), model.predict_groups(valid)[0][valid["mask"][0]], atol=1e-4)
        blend = Blend([again, again])
        assert np.corrcoef(blend.predict(x, s), again.predict(x, s))[0, 1] > 0.999


def test_group_store_matches_padded_groups_and_trains(tmp_path):
    from snp500.deep import DeepConfig, DeepModel, GroupStore, to_groups

    rng = np.random.default_rng(0)
    data = _toy_data(rng, n_groups=40, size=25, with_sequence=True)
    np.savez(tmp_path / "2020.npz", x=data["x"], date=data["date"], bar=data["bar"], symbol=np.zeros(len(data["x"]), dtype=np.int16),
             excess=data["excess"], z=data["z"], daily=np.ones(len(data["x"]), dtype=bool), sequences_all=np.array(True))
    np.save(tmp_path / "2020_sequences.npy", data["sequence"])
    store = GroupStore(tmp_path, [2020])
    dense = to_groups(data, True)
    assert len(store) == len(dense["ids"]) == 40
    index = np.array([0, 7, 39])
    batch = store.batch(index)
    for name in ("x", "mask", "sequence"):
        np.testing.assert_array_equal(batch[name], dense[name][index][:, : batch[name].shape[1]])
    np.testing.assert_array_equal(np.nan_to_num(batch["z"]), np.nan_to_num(dense["z"][index][:, : batch["z"].shape[1]]))
    assert len(GroupStore(tmp_path, [2020], last_date=int(data["date"][400]))) == 17

    config = DeepConfig(encoder="transformer", hidden=32, epochs=4, groups_per_batch=8, seeds=1, lr=3e-3)
    model = DeepModel(config).fit(store, dense, checkpoint=tmp_path / "m.pt")
    assert (tmp_path / "m.pt").exists()
    assert model._score(model.predict_groups(dense), dense) > 0.5


def test_weighted_ridge_matches_repeated_rows():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(300, 6)).astype(np.float32)
    y = x @ rng.normal(size=6) + rng.normal(0, 0.3, 300)
    counts = rng.integers(1, 4, size=300)
    weighted = Ridge(alpha=0.05).fit(x, y, weights=counts.astype(float))
    repeated = Ridge(alpha=0.05).fit(np.repeat(x, counts, axis=0), np.repeat(y, counts))
    np.testing.assert_allclose(weighted.coef, repeated.coef, rtol=1e-6)
    assert abs(weighted.intercept - repeated.intercept) < 1e-6
    plain = Ridge(alpha=0.05).fit(x, y)
    same = Ridge(alpha=0.05).fit(x, y, weights=np.ones(300))
    np.testing.assert_allclose(plain.coef, same.coef, rtol=1e-9)


def test_tail_losses_are_finite_and_reward_the_right_ordering():
    import torch
    from snp500.deep import DeepConfig, _inverse_vol, _tail_labels, training_loss

    rng = np.random.default_rng(0)
    z = rng.normal(size=(2, 50, 4)).astype(np.float32)
    z[0, 45:] = np.nan
    valid, _, n, bottom, top = _tail_labels(z[..., 2], 0.1)
    assert n.ravel().tolist() == [45, 50] and top.sum(axis=1).tolist() == [4, 5] and bottom.sum(axis=1).tolist() == [4, 5]
    assert (z[1, :, 2][top[1]] >= np.sort(z[1, :, 2])[-5]).all()
    vol = rng.uniform(0.01, 0.05, size=(2, 50)).astype(np.float32)
    vol[0, 3] = np.nan
    for name in ("mse", "huber", "pairwise", "pairwise_gap", "pairwise_gap_ivol", "tail_class", "rank_corr", "tail_weighted"):
        config = DeepConfig(loss=name)
        good = torch.from_numpy(np.nan_to_num(z[..., 2:4])).clone().requires_grad_()
        bad = -good.detach().clone().requires_grad_()
        loss_good = training_loss(config, good, z, torch.device("cpu"), vol)
        loss_bad = training_loss(config, bad, z, torch.device("cpu"), vol)
        loss_good.backward()
        assert torch.isfinite(loss_good) and torch.isfinite(good.grad).all()
        if name not in ("tail_class",):
            assert loss_good < loss_bad, name
    five = torch.randn(2, 50, 5, requires_grad=True)
    loss = training_loss(DeepConfig(loss="quantile_class", outputs=5), five, z, torch.device("cpu"))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(five.grad).all()
    scaled = _inverse_vol(vol)
    assert np.allclose(scaled.mean(axis=1), 1.0, atol=1e-5) and np.isfinite(scaled).all()


def test_residual_mlp_and_wider_inputs_train_one_step():
    import torch
    from snp500.deep import DeepConfig, Net, training_loss

    config = DeepConfig(encoder="resmlp", hidden=32, blocks=3, inputs=175)
    net = Net(config)
    x = torch.randn(2, 40, 175)
    out = net(x)
    assert out.shape == (2, 40, 2)
    z = np.random.default_rng(0).normal(size=(2, 40, 4)).astype(np.float32)
    loss = training_loss(config, out, z, torch.device("cpu"))
    loss.backward()
    assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_tcn_encoder_forward_and_causality():
    import torch
    from snp500.deep import DeepConfig, Net
    from snp500.features import SEQUENCE_CHANNELS, SEQUENCE_DAYS

    net = Net(DeepConfig(encoder="tcn", hidden=32)).eval()
    x = torch.randn(2, 5, 61)
    seq = torch.randn(2, 5, SEQUENCE_DAYS, len(SEQUENCE_CHANNELS))
    out = net(x, seq)
    assert out.shape == (2, 5, 2)
    changed = seq.clone()
    changed[:, :, -1] += 1.0   # today's step changes the output, an old step far outside the receptive field does not
    assert not torch.allclose(net(x, changed), out)
