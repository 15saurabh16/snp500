"""Appendix D of the results report: why the neural models trail LightGBM, and the loss tests (Plan 2, phases 1 and 2).

Reads the diagnostics JSON files that scripts/diagnostics.py writes into the models directory. Headline numbers use
2018-2023 only: 2024 is the tuning year for the LightGBM settings, the networks' architecture and learning rate, and the
earlier networks' stopping epochs, so pooling it favours the originals. Re-run the report after new JSON files appear.
"""

from __future__ import annotations

import json
from pathlib import Path

SIX = {"lightgbm": "LightGBM (all 12 times)", "lightgbm_1530": "LightGBM, 15:30 rows only", "ridge": "Ridge", "mlp": "MLP", "gru": "GRU", "transformer": "Transformer"}
LOSSES = {
    "mlp_mse": "Squared error (control)", "mlp_huber": "Huber", "mlp_pairwise": "Pairwise, unweighted", "mlp_pairwise_gap": "Pairwise, gap-weighted",
    "mlp_pairwise_gap_ivol": "Pairwise, gap + inverse vol", "mlp_tail_class": "Tail classification (2 logits)", "mlp_quantile_class": "Quantile classification (5 buckets)",
}
OBJECTIVES = {"mse": "Squared error (control)", "binary": "Binary top/bottom pair", "lambdarank": "LambdaRank, two-sided"}


def _load(models: Path, name: str):
    path = models / name
    return json.loads(path.read_text()) if path.exists() else None


def _ci(q: dict, key: str, digits: int, years: int) -> str:
    if not q or key not in q:
        return "&ndash;"
    v = q[key]
    return f"{v['mean']:+.{digits}f} [{v['low']:+.{digits}f}, {v['high']:+.{digits}f}]; {v['years_better']}/{years}"


def _ci4(q, key, digits=4):
    if not q or key not in q:
        return "&ndash;"
    v = q[key]
    return f"{v['mean']:+.{digits}f} [{v['low']:+.{digits}f}, {v['high']:+.{digits}f}]; {v['years_better']}/6"


def _row(d, key, label, base_key=None, with_trading=True):
    p = d["pooled"][key]
    t = p["trading"]
    q = d["paired"].get(key)
    return [label, f"{p['ic']:.4f}", f"{p['auc']:.4f}", f"{p['combined_tail_ic']:.4f}", f"{p['wspread_bp']:.1f}", f"{t['net_return_pct']:.1f}%",
            f"{t['sharpe']:.2f}" if "sharpe" in t else "&ndash;", f"{t['max_drawdown_pct']:.1f}%" if "max_drawdown_pct" in t else "&ndash;",
            _ci4(q, "auc"), _ci4(q, "wspread_bp", 1)]


def _compare_table(table, d, names, baseline_label):
    """Levels plus paired differences against the baseline of `d` (a diagnostics file written with Sharpe intervals)."""
    def cell(q, key, digits, years=True):
        v = (q or {}).get(key)
        if not v:
            return "&ndash;"
        return f"{v['mean']:+.{digits}f} [{v['low']:+.{digits}f}, {v['high']:+.{digits}f}]" + (f"; {v['years_better']}/6" if years and "years_better" in v else "")

    rows = []
    for key, label in names.items():
        if key not in d["pooled"]:
            continue
        p = d["pooled"][key]
        t = p["trading"]
        q = d["paired"].get(key)
        rows.append([label, f"{p['auc']:.4f}", f"{p['wspread_bp']:.1f}", f"{t['net_return_pct']:.1f}%", f"{t['sharpe']:.2f}",
                     cell(q, "auc", 4), cell(q, "wspread_bp", 1), cell(q, "sharpe", 2, years=False)])
    return table(["Model", "AUC", "Weighted spread, bp/day", "Net return", "Sharpe", f"AUC vs {baseline_label}", f"Spread vs {baseline_label}, bp/day", f"Sharpe vs {baseline_label}"], rows, "num wide split")


def _phase34(models: Path, table) -> str:
    """Phases 3 and 4: magnitude and missingness features, all 12 decision times, residual MLP and TCN."""
    mlp_f, lgb_f = _load(models, "diag_mlp_features_to2023.json"), _load(models, "diag_lgb_features_to2023.json")
    combos, vs_lgb, grid = _load(models, "diag_mlp_combos_to2023.json"), _load(models, "diag_mlp_vs_lgb_to2023.json"), _load(models, "tune_variants.json")
    if not (mlp_f and lgb_f and combos):
        return ""
    out = (
        "<h3>Phases 3 and 4: magnitude features, all decision times, residual MLP and TCN</h3>"
        "<p>The 57 ranked features keep only the order of stocks, so a stock that moved 10% and one that moved 3% look alike if they are neighbours. Three extra blocks were built for every row, aligned with the existing dataset "
        "(<code>scripts/build_extras.py</code>): <b>z</b>, a robust cross-sectional z-score of each raw feature (signed log, minus the median, divided by 1.4826 times the median absolute deviation, clipped at &plusmn;3); "
        "<b>h</b>, each stock's value against its own previous 60 sessions at the same decision time (at least 20 needed, today excluded, clipped at &plusmn;3); and <b>m</b>, flags for missing values (the rank features set these to 0, the same as a median stock). "
        "Same protocol as before: 2018&ndash;2023, the control is the plain model with the same settings and rows, differences are paired by month.</p>"
        "<p><b>MLP, 15:30 rows, squared error</b></p>"
        + _compare_table(table, mlp_f, {"mlp_mse": "Rank features only (control)", "mlp_f_z": "+ cross-sectional magnitude (z)", "mlp_f_h": "+ own-history z-score (h)",
                                        "mlp_f_zh": "+ both (z + h)", "mlp_f_zhm": "+ both + missing flags"}, "control")
        + "<p><b>LightGBM</b> (tuned squared error: 15 leaves, 8,000 rows per leaf, 300 trees, all 12 decision times)</p>"
        + _compare_table(table, lgb_f, {"lgb_tuned_mse": "Rank features only (control)", "lgbf_z": "+ cross-sectional magnitude (z)", "lgbf_h": "+ own-history z-score (h)",
                                        "lgbf_zh": "+ both (z + h)", "lgbf_zhm": "+ both + missing flags"}, "control")
        + "<ul>"
        "<li><b>Cross-sectional magnitude alone adds nothing</b>, for the MLP (AUC +0.0006) or LightGBM (&minus;0.0014).</li>"
        "<li><b>The MLP gains something from magnitude plus own-history</b> (AUC +0.0041, weighted spread +3.6 bp, better in all 6 years for both), but the intervals just include zero (Sharpe +0.30, &minus;0.01 to +0.64). Own-history alone is smaller, and the missing flags do not help.</li>"
        "<li><b>LightGBM gets nothing resolved from any extra block</b> (AUC &minus;0.0014 to +0.0021, every interval includes zero). Trees can already split on the ranks, so extra scale information adds little.</li>"
        "</ul>"
    )
    names = {"mlp_mse": "MLP, 15:30 rows (control)", "mlp_alltimes": "MLP trained on all 12 decision times", "resmlp": "Residual MLP", "mlp_f_zh": "MLP + z + h",
             "mlp_c_resmlp_zh": "Residual MLP + z + h", "mlp_c_alltimes_zh": "All 12 times + z + h", "mlp_c_resmlp_alltimes_zh": "Residual MLP + all 12 times + z + h",
             "mlp_tcn": "TCN on the 60-day history", "mlp_tcn_zh": "TCN + z + h"}
    out += (
        "<p><b>Training on all decision times, residual MLP, TCN and combinations</b></p>"
        "<p>All-times training uses every decision time of the day (12 times the rows; validation and test stay at 15:30, 6 epochs). The residual MLP is a linear projection, 2 blocks of layer normalisation, a two-layer feed-forward and a skip connection, then a layer norm; its width, depth and dropout were chosen among six settings by 2024 AUC "
        "(see below). The TCN is five dilated causal convolution layers (kernel 3, dilations 1 to 16, 32 channels, receptive field 63 days) over the 60-day history, joined to the tabular features. None of these was tuned further.</p>"
        + _compare_table(table, combos, names, "control")
    )
    if grid:
        rows = [[k.replace("resmlp_", "").replace("_b", ", blocks ").replace("_d", ", dropout ").replace("h", "width ", 1), f"{v['auc']:.4f}", f"{v['ic']:.4f}"] for k, v in sorted(grid.items(), key=lambda kv: -kv[1]["auc"]) if k.startswith("resmlp_")]
        out += ("<p><b>Residual MLP settings on 2024</b> (3 seeds; the earlier plain-MLP grid had a best AUC of 0.5282 and a median of 0.5265 for squared error)</p>" + table(["Setting", "2024 AUC", "2024 rank corr."], rows, "num"))
    if vs_lgb:
        out += (
            "<p><b>Best MLP variants against the tuned LightGBM</b></p>"
            + _compare_table(table, vs_lgb, {"lgb_tuned_mse": "LightGBM, tuned squared error", "mlp_mse": "MLP, 15:30 rows", "mlp_f_zh": "MLP + z + h", "mlp_alltimes": "MLP, all 12 times",
                                             "mlp_c_alltimes_zh": "All 12 times + z + h", "resmlp": "Residual MLP", "mlp_tcn": "TCN"}, "LightGBM")
        )
    out += (
        "<ul>"
        "<li><b>None of these changes is resolved against the plain MLP.</b> The residual MLP, all-times training and the TCN each improve dollar results somewhat (net return 35&ndash;38% against 24%, Sharpe 0.67&ndash;0.76 against 0.49), with AUC changes of +0.0005 to +0.0030 and wide intervals.</li>"
        "<li><b>The gains do not stack.</b> Adding the residual encoder to z + h lowers every number; adding all-times training to z + h removes the AUC gain (+0.0000) while leaving the best dollar numbers (net return 47.9%, Sharpe 0.92). If z + h were a real improvement, I would expect it to survive combination. Seeing it vanish suggests the individual gains are partly noise.</li>"
        "<li><b>Against LightGBM, no variant is separated either way.</b> The plain MLP is 0.53 Sharpe below LightGBM (interval &minus;1.06 to +0.09); the better variants are 0.10 to 0.36 below, with intervals that include zero and positive values. The gap in dollar spread (LightGBM 12.2 bp a day against 3 to 7 bp lower for the variants) is not resolved.</li>"
        "<li>More than a dozen variants were tried on 6 test years, so any one that looks good needs a fresh test before it is believed.</li>"
        "</ul>"
    )
    return out


def _phase5(models: Path, table) -> str:
    """Peer and cluster features, and the time of day at which the book is set."""
    out = ""
    mlp, lgb = _load(models, "diag_mlp_peers_to2023.json"), _load(models, "diag_lgb_peers_to2023.json")
    if mlp and lgb:
        out += (
            "<h3>Peer and cluster features</h3>"
            "<p>The earlier features describe a stock's relation to broad factors (beta and five principal components) but not to particular other stocks. Two blocks of 9 features each were added "
            "(<code>scripts/build_peers.py</code>), ranked across stocks like the standard features. Every 21 sessions each stock's relations are re-estimated from the last 120 completed sessions only: daily returns with the equal-weight market removed "
            "(each stock's own beta), standardised, and correlated. <b>Peers:</b> the 10 most positively correlated stocks, weighted by correlation; features are the peers' return since the prior close and over 1, 5 and 20 days, the stock minus its peers over the same four horizons, and the mean correlation. "
            "<b>Clusters:</b> average-linkage clustering of 1 minus correlation into 30 groups; features are the cluster's leave-one-out return over the same four horizons, the stock minus the cluster, and the cluster's dispersion. No cluster identifier is used. "
            "A check confirmed that rows built through March 2024 are identical whether or not April is in the data. Settings (10 peers, 120 sessions, 21-session refresh, 30 clusters) were fixed in advance and not tuned.</p>"
            "<p><b>MLP, 15:30 rows, squared error</b></p>"
            + _compare_table(table, mlp, {"mlp_mse": "Rank features only (control)", "mlp_p": "+ peer features", "mlp_c": "+ cluster features", "mlp_pc": "+ both"}, "control")
            + "<p><b>LightGBM</b> (tuned squared error, all 12 decision times)</p>"
            + _compare_table(table, lgb, {"lgb_tuned_mse": "Rank features only (control)", "lgbf_p": "+ peer features", "lgbf_c": "+ cluster features", "lgbf_pc": "+ both"}, "control")
            + "<ul>"
            "<li><b>No signal found in this construction.</b> For the MLP the AUC changes are &minus;0.0008 to +0.0009 and for LightGBM &minus;0.0018 to +0.0010, every interval including zero. LightGBM's dollar results are slightly lower with peer features (Sharpe &minus;0.11, net return 41.1% against 49.3%), also unresolved.</li>"
            "<li>The condition set for a graph model was that simpler peer features must first show signal. They did not, so no graph model was built. This does not rule out peer effects: other windows, peer counts, shorter-horizon lead-lag, or real industry labels (the data has none) were not tried.</li>"
            "</ul>"
        )
    pers, lm, ll = _load(models, "leadlag_persistence.json"), _load(models, "diag_mlp_lead_to2023.json"), _load(models, "diag_lgb_lead_to2023.json")
    if pers and lm and ll:
        sm = pers["summary"]
        out += (
            "<h3>Lead-lag features</h3>"
            "<p>The peer features above are chosen by same-day correlation, so they say who moves together, not who moves first. A true lead-lag version (<code>scripts/build_leadlag.py</code>) estimates, every 21 sessions from the last 250, "
            "the correlation of each stock's market-neutral return today with every other stock's return the day before. Each stock keeps the 10 stocks with the largest absolute lagged correlation, weighted by the signed correlation (so a stock whose move tends to reverse counts negatively). "
            "Six features per row, ranked like the others: the leaders' implied return so far today, over the last session and over the last 5 sessions; the stock's gap to the first two; and the mean strength of the relation. "
            "As before, rows built through March 2024 are identical whether or not April is in the data.</p>"
            "<p><b>Do the relations persist?</b> Before any model was fitted, the leaders chosen at each refresh were scored on the 21 sessions that followed. The measure is the mean of sign(weight) times the out-of-sample correlation, which is about zero if the relations are noise. "
            "A planted-relation test showed it separates real relations (0.087 for the strongest 5% of pairs) from noise (about &minus;0.04).</p>"
            + table(["Chosen pairs", "Refreshes", "Mean out-of-sample correlation", "Standard error", "Share of refreshes positive"],
                    [[("All" if k == "all" else "Strongest 5%"), f"{v['refreshes']}", f"{v['mean_signed_oos_correlation']:.4f}", f"{v['standard_error']:.4f}", f"{100 * v['share_positive']:.0f}%"] for k, v in sm.items()], "num")
            + "<p><b>MLP, 15:30 rows</b></p>"
            + _compare_table(table, lm, {"mlp_mse": "Rank features only (control)", "mlp_l": "+ lead-lag features"}, "control")
            + "<p><b>LightGBM</b> (tuned squared error, all 12 decision times)</p>"
            + _compare_table(table, ll, {"lgb_tuned_mse": "Rank features only (control)", "lgbf_l": "+ lead-lag features"}, "control")
            + "<ul>"
            "<li><b>The selected leaders are almost entirely noise.</b> At three sample dates the chosen pairs had a mean absolute lagged correlation of 0.175 to 0.178, against 0.159 to 0.162 in a simulation of pure noise with the same window and number of candidate stocks, so most of the apparent strength is what picking the top 10 of about 370 candidates produces by itself. "
        "About 0.001 survives out of sample (about 2 standard errors from zero, positive in 58% of refreshes). The strongest 5% of pairs hold up no better than the rest.</li>"
            "<li><b>The models show nothing.</b> MLP AUC +0.0010 and LightGBM +0.0003, intervals including zero, and slightly lower dollar results (Sharpe &minus;0.02 and &minus;0.09). Daily lead-lag among individual stocks is a weak, unstable source here, so a graph model built on these relations was not attempted.</li>"
            "</ul>"
        )
    dt_ = _load(models, "decision_time_2018_2023.json")
    if dt_:
        rows = []
        for slot, v in dt_.items():
            hh, mm = divmod(9 * 60 + 30 + int(slot), 60)
            rows.append([f"{hh:02d}:{mm:02d}", f"{v['rank_corr']:.4f}", f"{v['auc']:.4f}", f"{v['spread_bp']:.1f}", f"{v['net_return_pct']:.1f}%", f"{v['sharpe']:.2f}", f"{v['gross_edge_bp']:.1f}", f"{v['turnover_per_day']:.2f}"])
        out += (
            "<h3>Does the time of day matter?</h3>"
            "<p>The 15:30 decision time was a design choice, never tested. One tuned LightGBM (15 leaves, 8,000 rows per leaf, 300 trees) was trained on all 12 decision times over the eight years before each test year and scored at each time, "
            "each against that time's own next-day return, with a book set once a day at that time under the original settings (<code>scripts/decision_time.py</code>). 2018&ndash;2023. The 15:30 row reproduces the earlier run (49.0% and Sharpe 1.02 against 49.3% and 1.02).</p>"
            + table(["Decision time", "Rank corr.", "AUC", "Equal-weight decile spread, bp/day", "Net return", "Sharpe", "Gross edge, bp", "Turnover / day"], rows, "num wide")
            + "<ul>"
            "<li><b>The profile is flat.</b> Sharpe runs from 0.84 (14:00) to 1.07 (13:00), AUC from 0.5133 to 0.5178, and turnover is 0.60 at every time. The midday times (12:00, 13:00) are highest, but the twelve books hold nearly the same stocks, no paired interval was computed, and choosing the best of 12 on these years would be selection on the data being judged.</li>"
            "<li>There is no case from this test for moving the book from 15:30. Trading at several times, or averaging forecasts across times, was not tested.</li>"
            "</ul>"
        )
    return out


def _further(models: Path, table) -> str:
    """Oracle ceiling, the Huber objective, and the tuned comparisons (everything after the fixed-setting tests)."""
    out = ""
    oracle = _load(models, "oracle_2018_2023.json")
    if oracle:
        rows = []
        for name, v in oracle.items():
            yearly = list(v["return_per_year_pct"].values())
            rows.append([name, f"{v['total_return_pct']:,.0f}%", f"{min(yearly):,.0f}% to {max(yearly):,.0f}%", f"{v['sharpe']:.1f}", f"{v['max_drawdown_pct']:.1f}%",
                         f"{v['weighted_spread_bp_per_day']:.0f}", f"{v['turnover_per_day']:.2f}"])
        out += (
            "<h3>Ceiling: a model that knows next-day returns</h3>"
            "<p>The score is each stock's realised next-day excess return, for the same stocks and times as the saved forecasts, traded by the same book (top and bottom 10%, inverse-volatility weights, 2% cap, 1 bp per trade, closed at each month end). "
            "&ldquo;Half gap&rdquo; is the original setting; &ldquo;full gap&rdquo; replaces the whole book each day, which is what perfect one-day foresight would want. Returns are on $10M with P&amp;L summed, not compounded. This is a look-ahead ceiling, not a strategy.</p>"
            + table(["2018&ndash;2023", "Total return", "Per year", "Sharpe", "Max drawdown", "Weighted spread, bp/day", "Turnover / day"], rows, "num wide")
            + "<ul><li>The best real model captures about 1.5% of the perfect spread (9 bp a day of 603). The ceiling is for this design only: once a day at 15:30, 10% tails, one-day holds. "
            "It ignores capacity and market impact, so the largest movers could not be filled at these prices.</li></ul>"
        )
    head = ["Model", "Rank corr.", "AUC", "Weighted spread, bp/day", "Net return", "Sharpe", "Max drawdown"]
    # Huber at fixed settings
    rows, base_rows = [], []
    for n in (15, 50, 150):
        d = _load(models, f"diag_huber_t{n}_to2023.json")
        if d is None:
            continue
        for key, label in ((f"lgb_mse_t{n}", f"Squared error, {n} trees"), (f"lgb_huber05_t{n}", f"Huber 0.5, {n} trees"), (f"lgb_huber1_t{n}", f"Huber 1, {n} trees"), (f"lgb_huber2_t{n}", f"Huber 2, {n} trees")):
            r = _row(d, key, label)
            q = d["paired"].get(key)
            rows.append(r[:6] + [_ci4(q, "ic"), _ci4(q, "auc"), _ci4(q, "wspread_bp", 1)])
    if rows:
        out += (
            "<h3>The Huber objective on LightGBM</h3>"
            "<p>LightGBM with its Huber objective (threshold in standardised-label units, labels clipped at &plusmn;4), at the earlier settings and untuned, against squared error at the same number of trees.</p>"
            + table(["LightGBM", "Rank corr.", "AUC", "Combined-tail IC", "Weighted spread, bp/day", "Net return", "Rank corr. vs squared error", "AUC vs squared error", "Weighted spread vs squared error, bp/day"], rows, "num wide split")
            + "<ul>"
            "<li><b>Huber improves rank quality at every setting tried.</b> The AUC change is positive in all nine, with intervals excluding zero in most and 5 or 6 of 6 years better. Rank correlation at 150 trees rises from 0.0177 to 0.0230&ndash;0.0266.</li>"
            "<li><b>The dollar spread is higher in all nine (+0.6 to +3.2 bp) but no interval excludes zero.</b> Net return is lower at 15 trees and higher at 50 and 150.</li>"
            "<li>The MLP with a Huber loss did not show this (AUC +0.0039, interval including zero). Why trees gain more is not known.</li>"
            "</ul>"
        )
    # tuned
    tail = _load(models, "diag_tuned_tail_to2023.json")
    tuned_cfg = (_load(models, "tune_tail.json") or {}).get("best", {})
    huber_cfg = (_load(models, "tune_huber.json") or {}).get("best", {})
    inc = _load(models, "diag_huber_tuned_to2023.json")
    if tail:
        names = {"lgb_tuned_mse": "Squared error (tuned)", "lgb_tuned_binary": "Binary top/bottom pair (tuned)", "lgb_tuned_lambdarank": "LambdaRank, two-sided (tuned)",
                 "lgb_tuned_binary_gap_ivol": "Weighted binary pair (tuned)", "lgb_tuned_huber1": "Huber 1 (tuned)"}
        rows = [_row(tail, k, v)[:3] + _row(tail, k, v)[4:] for k, v in names.items() if k in tail["pooled"]]
        pretty = {"mse": "squared error", "binary": "binary pair", "lambdarank": "LambdaRank", "binary_gap_ivol": "weighted binary pair", "huber1": "Huber 1"}
        cfg = "; ".join(f"{pretty.get(o, o)}: {c.split('|', 1)[1].replace('|', ' / ')}" for o, c in {**tuned_cfg, **{'huber1': huber_cfg.get('huber1', '')}}.items() if c)
        out += (
            "<h3>Tuned on 2024, checked on 2018&ndash;2023</h3>"
            "<p>Each objective went through the same grid (leaves 15, 31 or 63; minimum rows per leaf 2,000 or 8,000; 150, 300 or 600 trees; Huber also at three thresholds), fitted on 2016 to 20 December 2023 and scored on 2024. "
            "The choice was the best 2024 AUC, not a trading result, and was then refitted in the 2018&ndash;2023 walk-forward. Chosen settings (leaves / minimum rows / trees): " + cfg + ". "
            "The weighted binary pair is a tree analogue of the gap- and inverse-volatility-weighted pairwise loss: a top/bottom model whose rows are weighted by their average gap to the other group, tail stocks also by inverse volatility. It is an approximation, not the same loss. "
            "Sharpe is on the continuous 2018&ndash;2023 daily series, so it is not comparable with the earlier mean of yearly Sharpes.</p>"
            + table(head + ["AUC vs tuned sq. error [95%]; years", "Spread vs tuned sq. error, bp/day"], rows, "num wide split")
        )
    if inc:
        names = {"lgb_mse_t15": "Incumbent: squared error, 15 trees", "lgb_mse_t150": "Squared error, 150 trees", "lgb_huber1_t150": "Huber 1, 150 trees, untuned", "lgb_tuned_huber05": "Huber 0.5 (tuned)",
                 "lgb_tuned_huber1": "Huber 1 (tuned)", "lgb_tuned_huber2": "Huber 2 (tuned)"}
        rows = [_row(inc, k, v)[:3] + _row(inc, k, v)[4:] for k, v in names.items() if k in inc["pooled"]]
        out += (
            "<p><b>Huber against the original incumbent</b> (squared error, 31 leaves, 15 trees)</p>"
            + table(head + ["AUC vs incumbent [95%]; years", "Spread vs incumbent, bp/day"], rows, "num wide split")
        )
    byyear = _load(models, "diag_tuned_vs_incumbent_to2023.json")
    if byyear:
        ys = [str(y) for y in range(2018, 2024)]
        label = {"lgb_mse_t15": "Incumbent (squared error, 15 trees)", "lgb_tuned_mse": "Squared error (tuned)", "lgb_tuned_huber1": "Huber 1 (tuned)", "lgb_tuned_binary_gap_ivol": "Weighted binary pair (tuned)"}
        out += (
            "<p><b>Net return by year, %</b></p>"
            + table(["Model"] + ys, [[v] + [f"{byyear['by_year'][k][y]['trading']['net_return_pct']:.1f}" for y in ys] for k, v in label.items() if k in byyear["by_year"]], "num wide")
        )
    sv_t, sv_i = _load(models, "diag_sharpe_vs_tunedmse_to2023.json"), _load(models, "diag_sharpe_vs_incumbent_to2023.json")
    if sv_t and sv_i:
        names = {"lgb_tuned_mse": "Squared error (tuned)", "lgb_tuned_binary": "Binary pair (tuned)", "lgb_tuned_lambdarank": "LambdaRank (tuned)", "lgb_tuned_binary_gap_ivol": "Weighted binary pair (tuned)",
                 "lgb_tuned_huber05": "Huber 0.5 (tuned)", "lgb_tuned_huber1": "Huber 1 (tuned)", "lgb_tuned_huber2": "Huber 2 (tuned)"}

        def sharpe_cell(d, k):
            q = (d["paired"].get(k) or {}).get("sharpe")
            return f"{q['mean']:+.2f} [{q['low']:+.2f}, {q['high']:+.2f}]" if q else "&ndash;"

        rows = []
        for k, v in names.items():
            sharpe = sv_t["pooled"][k]["trading"]["sharpe"] if k in sv_t["pooled"] else sv_i["pooled"][k]["trading"]["sharpe"]
            rows.append([v, f"{sharpe:.2f}", sharpe_cell(sv_t, k), sharpe_cell(sv_i, k)])
        out += (
            "<h3>Paired Sharpe differences, 2018&ndash;2023</h3>"
            "<p>The Sharpe of two books over the same period is one number each, so their difference has no error bar on its own. The interval here resamples whole months with replacement, the same months for both books, recomputes both Sharpes each time (10,000 draws) "
            "and takes the 2.5th and 97.5th percentiles of the difference. Because the books share most of their risk, the paired interval is much tighter than for two independent Sharpes. The Sharpe is annualised on the continuous daily series.</p>"
            + table(["LightGBM", "Sharpe", "Difference vs tuned squared error [95%]", "Difference vs incumbent [95%]"], rows, "num wide")
            + "<ul><li><b>Every interval includes zero.</b> The largest point differences (about +0.1 to +0.3) are smaller than the width of the interval (about 0.7 to 1.0), so the Sharpe gains seen above cannot be told from luck over these 6 years.</li></ul>"
        )
    c25_i, c25_t = _load(models, "diag_check2025_vs_incumbent.json"), _load(models, "diag_check2025_vs_tunedmse.json")
    if c25_i and c25_t:
        names = {"check25_incumbent": "Incumbent: squared error, 15 trees", "check25_tuned_mse": "Squared error (tuned)", "check25_tuned_huber1": "Huber 1 (tuned)"}

        def pair(d, k, key, digits):
            q = (d["paired"].get(k) or {}).get(key)
            return f"{q['mean']:+.{digits}f} [{q['low']:+.{digits}f}, {q['high']:+.{digits}f}]" if q else "&ndash;"

        levels, paired = [], []
        for k, v in names.items():
            p = c25_i["pooled"][k]
            t = p["trading"]
            levels.append([v, f"{p['ic']:.4f}", f"{p['auc']:.4f}", f"{p['wspread_bp']:.1f}", f"{t['net_return_pct']:.1f}%", f"{t['sharpe']:.2f}", f"{t['calmar']:.2f}", f"{t['max_drawdown_pct']:.1f}%"])
            paired.append([v, pair(c25_i, k, "auc", 4), pair(c25_i, k, "sharpe", 2), pair(c25_t, k, "auc", 4), pair(c25_t, k, "sharpe", 2)])
        out += (
            "<h3>A single labelled run on 2025</h3>"
            "<p>The three models were named before the run and nothing was chosen from it: the incumbent, the squared-error model tuned on 2024 and the tuned Huber 1 model, each fitted on 2017 to 20 December 2024. "
            "2025 is not a clean selection year (it was used for the earlier six-candidate comparison). The incumbent's 2025 Sharpe here, 1.70, matches the 1.69 in section 9, which checks that this pipeline reproduces the earlier one. "
            "Intervals resample months within 2025, so those for Sharpe are wide.</p>"
            + table(["2025", "Rank corr.", "AUC", "Weighted spread, bp/day", "Net return", "Sharpe", "Calmar", "Max drawdown"], levels, "num wide")
            + table(["Paired differences, 2025", "AUC vs incumbent", "Sharpe vs incumbent", "AUC vs tuned squared error", "Sharpe vs tuned squared error"], paired, "num wide")
            + "<ul>"
            "<li><b>Neither tuned model beats the incumbent in 2025.</b> The incumbent has the highest rank correlation (0.0276), AUC (0.5314) and Sharpe (1.70). The tuned squared-error model is below it on AUC (&minus;0.0105, interval &minus;0.0193 to &minus;0.0022).</li>"
            "<li><b>Huber's rank-quality lead does not repeat.</b> Against tuned squared error its AUC is +0.0009 (&minus;0.0085 to +0.0109) and its Sharpe &minus;0.19 (&minus;1.05 to +0.29). Its net return and Sharpe are the lowest of the three.</li>"
            "<li>One year, with a Sharpe interval about 1.8 wide, so this neither rules out a small gain nor supports one.</li>"
            "</ul>"
        )
    mlp = _load(models, "diag_mlp_tuned_to2023.json")
    mlp_cfg = (_load(models, "tune_mlp.json") or {}).get("best", {})
    if mlp:
        names = {"mlp_tuned_mse": "Squared error (retuned)", "mlp_tuned_pairwise": "Pairwise, unweighted (retuned)", "mlp_tuned_pairwise_gap_ivol": "Pairwise, gap + inverse vol (retuned)",
                 "mlp_mse": "Squared error (untuned)", "mlp_pairwise": "Pairwise, unweighted (untuned)", "mlp_pairwise_gap_ivol": "Pairwise, gap + inverse vol (untuned)"}
        rows = [_row(mlp, k, v)[:6] + [_ci4(mlp["paired"].get(k), "auc"), _ci4(mlp["paired"].get(k), "wspread_bp", 1)] for k, v in names.items() if k in mlp["pooled"]]
        cfg = "; ".join(f"{l}: " + " / ".join(c.split("|")[1:]) for l, c in mlp_cfg.items())
        out += (
            "<h3>MLP retuned on 2024</h3>"
            "<p>The MLP's width, dropout, learning rate and weight decay (24 settings, 3 seeds, epoch per seed chosen on 2023, best 2024 AUC) were retuned for squared error, unweighted pairwise and the exact weighted pairwise loss, then run in the walk-forward with 5 seeds. "
            "Chosen settings (width / dropout / learning rate / weight decay): " + cfg + ".</p>"
            + table(["MLP", "Rank corr.", "AUC", "Combined-tail IC", "Weighted spread, bp/day", "Net return", "AUC vs retuned squared error", "Weighted spread vs retuned squared error, bp/day"], rows, "num wide")
            + "<ul><li>Retuning changed little. The retuned versions score level with or slightly below the untuned ones, and none of the three is resolved from the others.</li></ul>"
        )
    out += _phase34(models, table)
    out += _phase5(models, table)
    out += (
        "<h3>Take-aways and limits</h3>"
        "<ul>"
        "<li><b>The Huber objective was the one resolved gain on 2018&ndash;2023: LightGBM's rank quality.</b> Against tuned squared error, its AUC is +0.0074 (interval +0.0029 to +0.0118, 5 of 6 years) and its rank correlation 0.0256 against 0.0197. "
        "Its dollar results were level with tuned squared error (weighted spread +0.2 bp, net return 47.9% against 49.3%, Sharpe 1.08 against 1.02; the paired Sharpe difference is +0.06, interval &minus;0.28 to +0.42). "
        "<b>On a single run on 2025 the rank-quality lead did not repeat</b> (AUC +0.0009 against tuned squared error; Sharpe 1.43 against 1.62). Huber was picked for the retune after looking good on 2018&ndash;2023, so those years were not a blind test. It is not a candidate.</li>"
        "<li><b>Tuning squared error on 2024 by AUC looked helpful on 2018&ndash;2023</b> (net return 36.8% to 49.3%, Sharpe 0.81 to 1.02) but the paired differences are not resolved (Sharpe +0.21, interval &minus;0.25 to +0.60), and the gain is concentrated in 2020 (30.1% against 14.8%); several variants show the same 2020 jump. "
        "On 2025 the tuned model scored below the incumbent on AUC. Like the earlier retunes, it did not carry over.</li>"
        "<li><b>No other loss gave a resolved gain.</b> The binary pair is level with tuned squared error, two-sided LambdaRank is worse in dollars, and the weighted binary pair has the best dollar numbers (net 49.9%, Sharpe 1.12) but nothing resolved. On the MLP, none of the six losses or the retuning helped.</li>"
        "<li><b>Peer, cluster and lead-lag features and the time of day gave nothing either.</b> Correlation-based peer and cluster features and lagged-correlation leaders did not help the MLP or LightGBM (all intervals include zero), the chosen leaders' relations barely persist out of sample, so no graph model was built, and the book's results are flat across the day.</li>"
        "<li><b>The networks still trail on dollars, not rank.</b> Overall ranking is level with LightGBM. The extra features, all-times training, a residual MLP and a TCN narrow the dollar gap somewhat (best Sharpe 0.92 against 1.02), but nothing is resolved from the plain MLP or from LightGBM over 6 test years, and the gains do not stack. "
        "Cross-sectional magnitude on its own does nothing, for either model.</li>"
        "<li><b>Limits:</b> Huber was chosen for the retune after it looked good on 2018&ndash;2023, so those years are not a blind test of it; the tuned settings were chosen on a later year than the one tested; 6 test years; many variants and measures; one setting per MLP loss before the retune; "
        "the 2025 check is one year. Paired Sharpe intervals are in the table above: none excludes zero.</li>"
        "<li><b>Not tested:</b> the rank-correlation and tail-weighted squared-error losses (implemented, not run), the Huber loss on the MLP with a retune, a tuned TCN and a tuned MLP for the feature sets, features beyond the 57 (new raw inputs), and any of the MLP variants on 2025.</li>"
        "</ul>"
    )
    return out


def build(models: Path, table) -> str:
    six, six_all = _load(models, "diag_six_to2023.json"), _load(models, "diagnostics.json")
    losses = _load(models, "diag_losses_to2023.json")
    lgb = {n: _load(models, f"diag_lgb_t{n}_to2023.json") for n in (15, 50, 150)}
    if six is None or losses is None:
        return ""
    years = 6

    def metrics_row(d, key, label):
        p = d["pooled"][key]
        t = p["trading"]
        return [label, f"{p['ic']:.4f}", f"{p['auc']:.4f}", f"{p['combined_tail_ic']:.4f}", f"{p['spread_bp']:.1f} ({p['spread_t']:.1f})", f"{p['wspread_bp']:.1f} ({p['wspread_t']:.1f})",
                f"{p['persistence']:.2f}", f"{t['gross_edge_bp']:.1f}", f"{t['turnover_per_day']:.2f}", f"{t['net_return_pct']:.1f}%"]

    head = ["Model", "Rank corr.", "AUC", "Combined-tail IC", "Decile spread, bp/day (t)", "Weighted spread, bp/day (t)", "Forecast persistence", "Gross edge, bp", "Turnover / day", "Net return"]
    t_six = table(head, [metrics_row(six, k, v) for k, v in SIX.items()], "num wide")
    t_six_paired = table(["Model", "Rank corr. vs LightGBM", "AUC vs LightGBM", "Weighted spread vs LightGBM, bp/day"],
                         [[v, _ci(six["paired"].get(k), "ic", 4, years), _ci(six["paired"].get(k), "auc", 4, years), _ci(six["paired"].get(k), "wspread_bp", 1, years)]
                          for k, v in SIX.items() if k != "lightgbm"], "num wide")
    regimes = list(six["by_regime"]["lightgbm"])
    t_regime = table(["Model"] + [f"Rank corr., {r}" for r in regimes] + [f"Gross edge, {r}" for r in regimes],
                     [[v] + [f"{six['by_regime'][k][r]['ic']:.4f}" for r in regimes] + [f"{six['by_regime'][k][r]['trading']['gross_edge_bp']:.1f}" for r in regimes] for k, v in SIX.items()], "num wide")

    by_year = ""
    if six_all is not None:
        ys = [str(y) for y in range(2018, 2025)]
        hdr = ["Model"] + [y if y != "2024" else "2024 (tuning year)" for y in ys]
        by_year = (
            "<p style='page-break-after: avoid'><b>Rank correlation by year</b></p>" + table(hdr, [[v] + [f"{six_all['by_year'][k][y]['ic']:.4f}" for y in ys] for k, v in SIX.items()], "num wide")
            + "<p style='page-break-after: avoid'><b>Weighted spread by year, bp a day</b></p>" + table(hdr, [[v] + [f"{six_all['by_year'][k][y]['wspread_bp']:.1f}" for y in ys] for k, v in SIX.items()], "num wide")
        )

    edges = [six["pooled"][k]["trading"]["gross_edge_bp"] for k in SIX]
    turns = [six["pooled"][k]["trading"]["turnover_per_day"] for k in SIX]
    ics = [six["pooled"][k]["ic"] for k in SIX]
    aucs = [six["pooled"][k]["auc"] for k in SIX]

    t_loss = table(head, [metrics_row(losses, k, v) for k, v in LOSSES.items()], "num wide")
    t_loss_paired = table(["Loss", "Rank corr. vs control", "AUC vs control", "Combined-tail IC vs control", "Weighted spread vs control, bp/day"],
                          [[v, _ci(losses["paired"].get(k), "ic", 4, years), _ci(losses["paired"].get(k), "auc", 4, years), _ci(losses["paired"].get(k), "combined_tail_ic", 4, years),
                            _ci(losses["paired"].get(k), "wspread_bp", 1, years)] for k, v in LOSSES.items() if k != "mlp_mse"], "num wide")
    ys6 = [str(y) for y in range(2018, 2024)]
    t_loss_auc = table(["Loss"] + ys6, [[v] + [f"{losses['by_year'][k][y]['auc']:.4f}" for y in ys6] for k, v in LOSSES.items()], "num wide")

    lgb_rows, lgb_pending = [], []
    for n, d in lgb.items():
        if d is None:
            lgb_pending.append(n)
            continue
        for key, label in OBJECTIVES.items():
            name = f"lgb_{key}_t{n}"
            p = d["pooled"][name]
            q = d["paired"].get(name)
            lgb_rows.append([f"{label}, {n} trees", f"{p['ic']:.4f}", f"{p['auc']:.4f}", f"{p['wspread_bp']:.1f}", f"{p['trading']['gross_edge_bp']:.1f}", f"{p['trading']['net_return_pct']:.1f}%",
                             _ci(q, "auc", 4, years), _ci(q, "wspread_bp", 1, years)])
    t_lgb = table(["LightGBM objective", "Rank corr.", "AUC", "Weighted spread, bp/day", "Gross edge, bp", "Net return", "AUC vs squared error at the same trees", "Weighted spread vs squared error, bp/day"], lgb_rows, "num wide")
    pending_note = ""
    if lgb_pending:
        pending_note = f"<p style='page-break-after: avoid'><b>Not yet run:</b> {', '.join(str(n) for n in lgb_pending)} trees.</p>"

    return (
        "<h2>Appendix D. Why the neural models trail LightGBM: diagnostics and loss tests</h2>"
        "<p>Plan 2 asked why the networks score below LightGBM in the walk-forward and whether anything closes the gap. Phase 1 measures forecast quality, tail quality and turnover for the existing models. "
        "Phase 2 tests whether a loss aimed at the tails helps. Both use saved forecasts for every stock at 15:30 in each test year, refitted each year on the prior eight years (the walk-forward recipe), "
        "and trade them with the original settings: top and bottom 10%, inverse-volatility weights, half the gap, once a day, 1 bp per trade.</p>"
        "<div class='note'><b>2024 is left out of the headline numbers.</b> It is the tuning year for the LightGBM settings and trading settings, for the networks' architecture and learning rate, and (for the earlier networks) for the stopping epoch, "
        "so pooling it favours the originals. Every table below covers 2018&ndash;2023 unless it says otherwise, and the per-year tables show 2024 separately. The settings were still chosen on a later year than the one tested, "
        "which is a mild forward-looking bias that cannot be removed without retuning.</div>"
        "<h3>Measures</h3>"
        "<ul>"
        "<li><b>Rank corr.:</b> each day, the rank correlation between forecast and next-day excess return over all stocks, averaged over days.</li>"
        "<li><b>AUC:</b> each day, the chance that a randomly chosen stock from the top 10% of forecasts has a higher next-day return than one from the bottom 10%. 0.5 is chance. It ignores how large the returns are.</li>"
        "<li><b>Combined-tail IC:</b> rank correlation between forecast and return over the top and bottom 10% together.</li>"
        "<li><b>Decile spread:</b> average return of the top forecast decile minus the bottom decile, equal-weighted. <b>Weighted spread:</b> the same for the book's own weights (inverse volatility, 2% cap), in basis points a day; t-statistics treat days as independent.</li>"
        "<li><b>Persistence:</b> day-to-day rank correlation of each stock's forecast. <b>Gross edge:</b> before-cost profit per dollar traded, against the 1 bp cost. <b>Net return:</b> total after costs on $10M, 2018&ndash;2023.</li>"
        "<li><b>Paired comparisons:</b> differences taken on the same days, with a 95% interval from resampling whole months. The count after the interval is the number of years in which the difference was positive. "
        "A difference counts only if the interval excludes zero and the sign holds in at least 5 of the 6 years.</li>"
        "</ul>"
        "<h3>Phase 1: the existing models</h3>"
        "<p>The ridge, LightGBM and the networks here are the earlier recipes (the networks with the stopping epoch fixed from 2024 and 5 seeds averaged), refitted for 2018&ndash;2023. The extra row, LightGBM on 15:30 rows only, is a control for the networks' smaller training set.</p>"
        + t_six
        + "<p style='page-break-after: avoid'><b>Differences from LightGBM, paired</b></p>"
        + t_six_paired
        + "<ul>"
        f"<li><b>Overall forecast quality is the same for all six.</b> Rank correlation runs from {min(ics):.4f} to {max(ics):.4f} and AUC from {min(aucs):.4f} to {max(aucs):.4f}; no paired interval excludes zero.</li>"
        "<li><b>The gap, where there is one, is in the dollar spread</b>: 9.0 bp a day for LightGBM against 5.7 to 5.8 for the MLP and GRU, with the transformer at 8.2. None of these differences is resolved (for the MLP, &minus;3.3 with an interval of &minus;8.5 to +2.0).</li>"
        f"<li><b>Turnover is not the cause.</b> Daily turnover is {min(turns):.2f} to {max(turns):.2f} of capital for every model and about 30% of daily tail changes are boundary churn for all of them. Persistence differs a lot (ridge 0.71, LightGBM 0.42) without changing turnover. "
        f"Every model earns {min(edges):.1f} to {max(edges):.1f} bp of gross edge per dollar traded against the 1 bp cost.</li>"
        "<li><b>Fewer training rows may cost LightGBM something:</b> trained on 15:30 rows only, it loses 0.0017 of rank correlation (paired) and 0.9 bp of gross edge. The paired intervals include zero.</li>"
        "</ul>"
        "<h3>By volatility regime</h3>"
        "<p>Terciles of the trailing 20-day volatility of the equal-weight market over 2018&ndash;2023, for description only.</p>"
        + t_regime
        + "<ul><li>Most of the gross edge comes from the high-volatility third for every model (6.9 to 9.3 bp). In the low-volatility third the MLP and GRU earn about 0.3 to 1.1 bp, close to the cost, against 2.1 to 2.3 for LightGBM and the transformer.</li></ul>"
        "<h3>By year</h3>"
        + by_year
        + "<ul><li>2021 and 2022 are weak for every model. In 2022 the networks' rank correlation is below zero (MLP &minus;0.0024, GRU &minus;0.0070, transformer &minus;0.0043) while LightGBM's is +0.0083, and 2022 weighted spreads are negative for the networks. "
        "The gap between the networks and LightGBM is concentrated in 2022 and 2023 (in 2023 the MLP's weighted spread is negative against +12.0 bp for LightGBM), so it rests on two years.</li></ul>"
        "<h3>Phase 2: does a tail-focused loss help?</h3>"
        "<p>Only the loss changes: the tuned MLP, the same features and rows. Each test year's model trains on the eight years before it except the last, which is held out; each of 5 seeds keeps its best epoch by rank correlation on that held-out year. "
        "Every loss, squared error included, uses this one protocol, so the squared-error run here, not the earlier fixed-epoch MLP, is the control. It reproduces the earlier MLP's overall rank correlation (0.0182 against 0.0183 over 2018&ndash;2024).</p>"
        + table(["Loss", "What it does"], [
            ["Squared error", "The control: squared error on the 1-day and 5-day standardised excess returns."],
            ["Huber", "The same targets with Huber loss (threshold 1 standard deviation) in place of squared error."],
            ["Pairwise, unweighted", "Each day, the top 10% by realised return should score above the other 90%, and the bottom 10% below the other 90% (logistic loss on the score difference). The 5-day head keeps squared error."],
            ["Pairwise, gap-weighted", "The same pairs, each weighted by the gap between the two stocks' standardised returns."],
            ["Pairwise, gap + inverse vol", "Also weighted by the tail stock's inverse 20-day volatility (scaled to mean 1 each day), like the book's own weights."],
            ["Tail classification", "Two logits, in the top 10% and in the bottom 10%; the trading score is their difference."],
            ["Quantile classification", "Five equal-count return buckets with a softmax; the trading score is the probability of the top bucket minus the bottom bucket."],
        ], "")
        + t_loss
        + "<p style='page-break-after: avoid'><b>Differences from the control, paired</b></p>"
        + t_loss_paired
        + "<p style='page-break-after: avoid'><b>AUC by year</b></p>"
        + t_loss_auc
        + "<ul>"
        "<li><b>No loss meets the rule.</b> Huber has the best AUC change (+0.0039, improving in 5 of 6 years) but its interval includes zero, and its net return is the lowest of the group.</li>"
        "<li><b>Unweighted pairwise is about neutral</b> (AUC +0.0017, 3 of 6 years). Quantile classification matches the control.</li>"
        "<li><b>The gap-weighted losses and tail classification rank slightly worse</b> (AUC &minus;0.0012 to &minus;0.0020) <b>but show higher gross edge and net return</b> (29&ndash;31% against 24%). Their weighted-spread gains (+0.5 to +1.7 bp) have intervals of about &minus;2.5 to +5, so they are not resolved. "
        "With 6 losses and several measures on 6 years, a gain of this size could be luck. Inverse-volatility weighting added nothing over gap weighting alone.</li>"
        "<li><b>A possible rank-against-magnitude pattern, not established.</b> Losses that care about order (Huber, unweighted pairwise) score higher on AUC; losses that care about return size score higher on money measures. Huber's long-side picks have smaller average moves "
        "than the control's (137 bp against 149 bp mean absolute return), but the picture does not line up across all five losses.</li>"
        "<li><b>Seed noise is as large as these differences.</b> The control's per-seed rank correlation runs from 0.0153 to 0.0191 over 2018&ndash;2024.</li>"
        "</ul>"
        "<h3>LightGBM objectives as a control</h3>"
        "<p>If a tail objective helped the networks only because they were weak, it should still help LightGBM. Squared error is compared with a binary top-10% and bottom-10% pair of models (score = difference of probabilities) and with two-sided LambdaRank (five relevance grades; one model for the top and one, on reversed grades, for the bottom). "
        "Same parameters as the earlier walk-forward, trained on all 12 decision times a day.</p>"
        + t_lgb
        + pending_note
        + "<ul>"
        "<li><b>No tail objective beats squared error by a resolved margin.</b> At 15 and 50 trees the binary pair is worse, with intervals that exclude zero, and LambdaRank trails it on the dollar spread.</li>"
        "<li><b>The deficit at 15 and 50 trees was mostly under-fitting.</b> At 150 trees the binary pair catches up with squared error: AUC +0.0017 (interval &minus;0.0032 to +0.0068, 4 of 6 years), weighted spread &minus;0.5 bp (&minus;4.5 to +3.6), net return 43.1% against 40.0%. "
        "LambdaRank's AUC is +0.0032 (&minus;0.0020 to +0.0088, 5 of 6 years) but its weighted spread is 3.4 bp lower (&minus;7.7 to +1.1) and its net return 33.7%. Neither difference is resolved, in either direction.</li>"
        "<li><b>What this does and does not show.</b> A tail objective that is given enough trees does about as well as squared error, so the earlier weakness was not the objective itself. These are fixed settings; each objective was then tuned on 2024, below.</li>"
        "</ul>"
        + _further(models, table)
        + "<p class='caption'>Reproduce: <code>scripts/forecasts.py</code> (saved forecasts), <code>scripts/loss_tests.py</code> (losses and LightGBM objectives), <code>scripts/daily_vol.py</code> (volatilities for the inverse-volatility weights), "
        "<code>scripts/diagnostics.py --last-year 2023</code> (all measures). Result files are in <code>artifacts/diagnostics/</code>.</p>"
    )
