"""Build the results report (HTML) from the saved result files."""

import csv
import json
import sys
from pathlib import Path

data = Path(sys.argv[1])
models = data / "models"
out = Path(sys.argv[2])

m24 = json.loads((data / "report_2024.json").read_text())
wf = json.loads((models / "walk_forward.json").read_text())
deep_path = models / "walk_forward_deep.json"
wf_deep = json.loads(deep_path.read_text()) if deep_path.exists() else None
fits = {r["model"]: r for r in json.loads((models / "fit_results.json").read_text())}
deep_fits = {r["model"]: r for r in json.loads((models / "deep_fit_results.json").read_text())}
fits_v1 = {r["model"]: r for r in json.loads((data / "models_v1" / "fit_results.json").read_text())}
base = json.loads((data / "baselines_2010_2024.json").read_text())

NAMES_2024 = [
    ("do_nothing", "Do nothing"),
    ("daily_reversal_5", "5-day reversal rule (baseline)"),
    ("ridge_quantile", "Ridge regression"),
    ("gbdt_quantile", "LightGBM"),
    ("mlp_quantile", "MLP"),
    ("mlp_cross_quantile", "MLP + attention across stocks"),
    ("gru_quantile", "GRU on 60-day history"),
    ("transformer_quantile", "Transformer on 60-day history"),
    ("transformer_cross_quantile", "Transformer + attention across stocks"),
    ("blend_gbdt_mlp_quantile", "Blend: LightGBM + MLP"),
]


def money(v):
    return f"${v / 1e6:.2f}M" if abs(v) >= 1e6 else f"${v / 1e3:.0f}k" if v else "0"


def table(header, rows, cls=""):
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><tr>{head}</tr>{body}</table>'


# ---- 2024 table
rows_2024 = []
for key, label in NAMES_2024:
    m = m24[key]
    rows_2024.append([
        label, money(m["pnl"]), f"{100 * m['return_on_capital']:.1f}%", f"{100 * m['return_on_exposure']:.1f}%",
        f"{m['sharpe_daily']:.3f}", f"{m['sharpe_annualized']:.2f}", f"{m['calmar']:.2f}",
        f"{100 * m['max_drawdown'] / 1e7:.1f}%", f"{m['turnover_per_day']:.2f}",
    ])
table_2024 = table(
    ["Strategy", "P&L", "Return on capital", "Return on exposure", "Sharpe (daily)", "Sharpe (annual)", "Calmar", "Max draw-down", "Turnover / day"],
    rows_2024, "num wide",
)

# ---- chart: cumulative P&L 2024
SERIES = [
    ("daily_reversal_5", "5-day reversal rule", "#2a78d6"),
    ("ridge_quantile", "Ridge", "#eb6834"),
    ("gbdt_quantile", "LightGBM", "#1baf7a"),
    ("blend_gbdt_mlp_quantile", "LightGBM + MLP", "#eda100"),
]
with open(data / "daily_2024.csv") as f:
    daily = list(csv.DictReader(f))
dates = [r["date"] for r in daily]
W, H, L, R, T, B = 700, 300, 52, 130, 14, 28
curves = {}
for key, _, _ in SERIES:
    total, curve = 0.0, []
    for r in daily:
        total += float(r[key])
        curve.append(total / 1e6)
    curves[key] = curve
top = max(max(c) for c in curves.values())
bottom = min(0.0, min(min(c) for c in curves.values()))
ymax = 0.25 * (int(top / 0.25) + 1)
ymin = -0.25 * (int(-bottom / 0.25) + (1 if bottom < 0 else 0))
x = lambda i: L + (W - L - R) * i / (len(dates) - 1)
y = lambda v: T + (H - T - B) * (ymax - v) / (ymax - ymin)
svg = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica, Arial, sans-serif">']
ticks = [ymin + 0.25 * k for k in range(int(round((ymax - ymin) / 0.25)) + 1)]
for v in ticks:
    stroke = "#c3c2b7" if abs(v) < 1e-9 else "#e1e0d9"
    svg.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="{stroke}" stroke-width="1"/>')
    svg.append(f'<text x="{L - 6}" y="{y(v) + 3:.1f}" text-anchor="end" font-size="9" fill="#898781">${v:.2f}M</text>')
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
seen = set()
for i, d in enumerate(dates):
    mth = int(d[5:7])
    if mth not in seen:
        seen.add(mth)
        svg.append(f'<text x="{x(i):.1f}" y="{H - 10}" font-size="9" fill="#898781">{months[mth - 1]}</text>')
ends = sorted(((y(curves[k][-1]), k) for k, _, _ in SERIES))
placed, prev = {}, -1e9
for pos, k in ends:
    pos = max(pos, prev + 13)
    placed[k], prev = pos, pos
for key, label, color in SERIES:
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(curves[key]))
    svg.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    ex, ey = x(len(dates) - 1), y(curves[key][-1])
    svg.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3" fill="{color}"/>')
    svg.append(f'<line x1="{ex + 4:.1f}" y1="{ey:.1f}" x2="{ex + 10:.1f}" y2="{placed[key]:.1f}" stroke="{color}" stroke-width="1"/>')
    svg.append(f'<text x="{ex + 13:.1f}" y="{placed[key] + 3:.1f}" font-size="9.5" fill="#0b0b0b">{label} <tspan fill="#52514e">${curves[key][-1]:.2f}M</tspan></text>')
svg.append("</svg>")
legend = "".join(f'<span class="key"><span class="swatch" style="background:{c}"></span>{label}</span>' for _, label, c in SERIES)
chart = f'<div class="legend">{legend}</div>' + "".join(svg)

# ---- walk-forward tables
YEARS = ["2018", "2019", "2020", "2021", "2022", "2023"]
WF_ROWS = [("daily_reversal_5", "5-day reversal rule (baseline)", wf), ("ridge/daily_half_quantile", "Ridge regression", wf), ("gbdt/daily_half_quantile", "LightGBM", wf)]
if wf_deep:
    WF_ROWS += [("mlp/daily_half_quantile", "MLP", wf_deep), ("gru/daily_half_quantile", "GRU on 60-day history", wf_deep),
                ("gbdt+mlp/daily_half_quantile", "Blend: LightGBM + MLP", wf_deep), ("gbdt+gru/daily_half_quantile", "Blend: LightGBM + GRU", wf_deep)]
_wf_bn_path = models / "walk_forward_pnl.json"
if _wf_bn_path.exists():
    WF_ROWS.insert(3, ("gbdt/daily_half_quantile_bn", "LightGBM, beta-neutral", json.loads(_wf_bn_path.read_text())))
_wf_all_path = models / "wf_transformer_all.json"
if _wf_all_path.exists():
    WF_ROWS.append(("transformer_all/daily_half_quantile", "Transformer, trained on all 12 times", json.loads(_wf_all_path.read_text())))


def wf_table(key, fmt, suffix=""):
    rows = []
    for name, label, source in WF_ROWS:
        values = [source[name][yr][key] for yr in YEARS]
        rows.append([label] + [f"{v:{fmt}}{suffix}" for v in values] + [f"<b>{sum(values) / len(values):{fmt}}{suffix}</b>"])
    return table(["Strategy"] + YEARS + ["Mean"], rows, "num")


wf_note = "" if wf_deep else '<p class="note">The walk-forward runs for the neural models were still in progress when this report was generated, so only ridge and LightGBM appear here.</p>'

# ---- forecast quality
ic_rows = [
    ["Ridge, first feature set (34 features)", f"{fits_v1['ridge_a0.1_d1_from2010']['ic']:.4f}", "all 12 decision times a day"],
    ["LightGBM, first feature set", f"{fits_v1['gbdt_d1_from2016']['ic']:.4f}", "all 12 decision times a day"],
    ["Ridge, richer feature set (61 features)", f"{fits['ridge_a0.001_d1_from2010']['ic']:.4f}", "all 12 decision times a day"],
    ["LightGBM, richer feature set", f"{fits['gbdt_d1_from2016']['ic']:.4f}", "all 12 decision times a day"],
]
for key, label in [("ridge_daily", "Ridge"), ("gbdt_daily", "LightGBM"), ("mlp", "MLP"), ("mlp_cross", "MLP + attention across stocks"),
                   ("gru", "GRU on 60-day history"), ("transformer", "Transformer on 60-day history"), ("transformer_cross", "Transformer + attention across stocks")]:
    ic_rows.append([f"{label}, richer feature set", f"{deep_fits[key]['ic']:.4f}", "15:30 decision only"])
ic_table = table(["Model (1-day horizon)", "Rank correlation on 2024", "Rows scored"], ic_rows, "num")

# ---- baselines
BASE = [("intraday_reversal_5", "Intraday reversal, 5 min"), ("intraday_reversal_30", "Intraday reversal, 30 min"), ("intraday_reversal_120", "Intraday reversal, 120 min"),
        ("intraday_momentum_30", "Intraday momentum, 30 min"), ("vwap_reversal_30", "VWAP reversal, 30 min"), ("gap_fade", "Gap fade (10:00 to close)"),
        ("daily_reversal_1", "Daily reversal, 1 day"), ("daily_reversal_5", "Daily reversal, 5 days"), ("daily_momentum_20", "Daily momentum, 20 days")]
base_rows = []
for key, label in BASE:
    m = base[key]["all"]
    traded = m["turnover_per_day"] * m["days"] * 1e7
    base_rows.append([label, f"{m['turnover_per_day']:.1f}", f"{1e4 * (m['pnl'] + m['costs']) / traded:.2f} bp", f"{m['sharpe_annualized']:.2f}"])
base_table = table(["Rule", "Turnover / day (x capital)", "Gross edge per $ traded", "Annualized Sharpe after costs"], base_rows, "num")

gb, rd = wf["gbdt/daily_half_quantile"], wf["ridge/daily_half_quantile"]
mean = lambda d, k: sum(d[yr][k] for yr in YEARS) / len(YEARS)
best24 = m24["blend_gbdt_mlp_quantile"]
gb24 = m24["gbdt_quantile"]


FEATURE_GROUPS = [
    ("Returns today", [
        ("ret_1m, ret_5m, ret_15m, ret_30m, ret_60m, ret_120m", 6, "Price return over the last 1, 5, 15, 30, 60 and 120 minutes (close now / close k bars ago &minus; 1)"),
        ("ret_since_open", 1, "Close now / close of the first bar of the day &minus; 1"),
        ("gap", 1, "Close of the first bar / previous session's close &minus; 1"),
        ("ret_since_prior_close", 1, "Close now / previous session's close &minus; 1"),
        ("vwap_deviation", 1, "Close now / day-to-date VWAP &minus; 1, where VWAP = cumulative (bar VWAP x volume) / cumulative volume"),
        ("range_position", 1, "(close now &minus; lowest close today) / (highest close &minus; lowest close today); 0.5 if there is no range"),
    ]),
    ("Today's activity", [
        ("intraday_vol", 1, "Standard deviation of today's 1-minute log returns so far"),
        ("intraday_vol_vs_daily", 1, "intraday_vol x sqrt(390) / vol_20d"),
        ("volume_surprise", 1, "Dollar volume so far / (20-session median daily dollar volume x fraction of the session elapsed)"),
        ("recent_volume_share", 1, "Dollar volume in the last 30 minutes / dollar volume so far today"),
        ("trade_size", 1, "Dollar volume so far / number of trades so far"),
    ]),
    ("Today relative to recent history", [
        ("below_20d_high", 1, "Close now / highest daily close of the last 20 sessions &minus; 1"),
        ("above_20d_low", 1, "Close now / lowest daily close of the last 20 sessions &minus; 1"),
        ("move_in_sigmas", 1, "ret_since_prior_close / vol_20d"),
        ("price", 1, "Current price level"),
        ("first_30m_today", 1, "Return over the first 30 minutes of today"),
        ("residual_today", 1, "ret_since_prior_close &minus; beta_60d x the average ret_since_prior_close across all stocks in the data"),
    ]),
    ("Past returns, volatility and liquidity (fixed for the day)", [
        ("ret_1d, ret_2d, ret_5d, ret_10d, ret_20d, ret_60d", 6, "Return over the last k completed sessions (previous close / close k sessions earlier &minus; 1)"),
        ("vol_20d, vol_60d", 2, "Standard deviation of daily close-to-close returns over 20 and 60 sessions"),
        ("dollar_volume", 1, "Median daily dollar volume over 20 sessions"),
        ("dollar_volume_trend", 1, "5-session median dollar volume / 20-session median"),
    ]),
    ("Overnight versus intraday returns (fixed for the day)", [
        ("overnight_1d, overnight_5d, overnight_20d", 3, "Sum over the last k sessions of (open / previous close &minus; 1)"),
        ("intraday_1d, intraday_5d, intraday_20d", 3, "Sum over the last k sessions of (close / open &minus; 1)"),
    ]),
    ("Shape of recent sessions (fixed for the day)", [
        ("last_30m_1d, last_30m_5d", 2, "Return over the last 30 minutes of the previous session, and its average over the last 5 sessions"),
        ("first_30m_5d", 1, "Average first-30-minute return over the last 5 sessions"),
        ("close_location_1d", 1, "Previous session: (close &minus; low) / (high &minus; low); 0.5 if no range"),
        ("range_20d", 1, "Average of (high / low &minus; 1) over 20 sessions"),
        ("intraday_vol_20d", 1, "Average over 20 sessions of each day's intraday volatility"),
    ]),
    ("Return distribution and liquidity (fixed for the day)", [
        ("max_ret_20d, min_ret_20d", 2, "Largest and smallest daily return in the last 20 sessions"),
        ("skew_20d", 1, "Skewness of the last 20 daily returns"),
        ("illiquidity_20d", 1, "Average of |daily return| / daily dollar volume over 20 sessions"),
    ]),
    ("Market-adjusted (fixed for the day)", [
        ("beta_60d", 1, "Slope of the stock's daily returns on the equal-weight average daily return of all stocks, over 60 sessions"),
        ("idio_vol_60d", 1, "Standard deviation of the daily returns left after removing beta x market return, over 60 sessions"),
        ("residual_1d, residual_5d, residual_20d", 3, "Sum of the last k daily residual returns (return &minus; beta x market return)"),
    ]),
    ("Factor residuals and long momentum (fixed for the day)", [
        ("pca_residual_1d, pca_residual_5d", 2, "Daily return left after removing the first 5 principal components of the cross-section (fitted on 60 sessions of standardised returns), in units of the stock's own standard deviation; last day, and sum of the last 5 days"),
        ("momentum_120d", 1, "Previous close / close 120 sessions earlier &minus; 1"),
        ("momentum_250d_skip_20d", 1, "Close 20 sessions ago / close 250 sessions ago &minus; 1 (skips the most recent 20 sessions)"),
    ]),
    ("Market-wide, same for every stock at a given time (not ranked)", [
        ("time_of_day", 1, "Minutes since the open / 390"),
        ("market_ret_30m", 1, "Average 30-minute return across the universe"),
        ("market_ret_since_prior_close", 1, "Average ret_since_prior_close across the universe"),
        ("market_dispersion", 1, "Standard deviation of ret_since_prior_close across the universe"),
    ]),
]


def feature_table():
    rows, total = [], 0
    for group, items in FEATURE_GROUPS:
        count = sum(c for _, c, _ in items)
        rows.append(f'<tr class="grp"><td colspan="3">{group} &mdash; {count} features</td></tr>')
        for names, c, text in items:
            rows.append(f"<tr><td><code>{names}</code></td><td>{c}</td><td>{text}</td></tr>")
            total += c
    assert total == 61, total
    return '<table class="feat"><tr><th>Feature</th><th>#</th><th>Definition</th></tr>' + "".join(rows) + "</table>"


import re


def _markup(text):
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    text = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", text)
    return re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", text)


def _prose(text):
    text = re.sub(r"\b([A-Za-z])_\{([^}]*)\}", r"<i>\1</i><sub>\2</sub>", text)
    text = re.sub(r"\b([A-Za-z])_([A-Za-z0-9])\b", r"<i>\1</i><sub>\2</sub>", text)
    text = re.sub(r"\b([A-Za-z])\^([A-Za-z0-9])\b", r"<i>\1</i><sup>\2</sup>", text)
    return re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", text)


def _sized(svg, percent):
    return svg.replace('width="100%"', f'width="{percent}%" style="display:block;margin:0 auto"', 1)


def eq(label, text, note=""):
    extra = f'<div class="eqnote">{_prose(note)}</div>' if note else ""
    return f'<div class="eq"><span class="n">({label})</span>{_markup(text)}</div>{extra}'


def arch_section(fig1, fig2, fig3, table):
    variants = table(
        ["Variant", "Input per stock", "Mixing across days (own history)", "Mixing across stocks", "Parameters per network"],
        [
            ["MLP", "61 features", "none", "none", "49,026"],
            ["MLP + attention across stocks", "61 features", "none", "one attention layer", "181,506"],
            ["GRU", "61 features + 60-day history", "2-layer GRU", "none", "104,578"],
            ["Transformer", "61 features + 60-day history", "2-layer transformer over the days", "none", "136,770"],
            ["Transformer + attention across stocks", "61 features + 60-day history", "2-layer transformer over the days", "one attention layer", "269,250"],
        ],
        "split",
    )
    evidence = table(
        ["Pair", "Rank correlation, without then with attention", "Annualized Sharpe, without then with attention"],
        [["MLP", "0.0354 &rarr; 0.0380", "1.70 &rarr; 1.99"], ["Transformer", "0.0324 &rarr; 0.0314", "1.95 &rarr; 1.52"]],
        "num",
    )
    parts = [
        "<h2>Appendix B. Neural network architectures</h2>",
        "<p>The five networks share one design and differ in two switches: whether each stock's 60-session history is fed in (and how it is read), "
        "and whether a layer of attention across stocks is added. Hidden width is 128 and dropout 0.2 throughout.</p>",
        variants,
        "<p><b>The plain transformer does not model relationships between stocks.</b> Its attention runs across the 60 days of one stock's own history. "
        'Only the two "attention across stocks" variants let stocks influence each other.</p>',
        "<h3>How data is fed in</h3>",
        "<ul>"
        "<li><b>One training example is one cross-section:</b> all eligible stocks at one decision time. Cross-sections are padded to the widest one in a batch "
        "(up to about 300 stocks) and a mask marks the real stocks. A batch is 32 cross-sections: features of shape 32 x S x 61, histories of shape 32 x S x 60 x 8, "
        "and a mask of shape 32 x S, where S is the number of stocks.</li>"
        "<li><b>Padded slots are ignored in the loss.</b> Without attention across stocks, every stock in a cross-section is processed independently with the "
        "same weights, and no information passes between stocks. At trading time one cross-section, that day's eligible stocks, is passed through.</li>"
        "</ul>",
        "<h3>Notation</h3>",
        "<ul>"
        "<li>A cross-section has N stocks, indexed i = 1..N. Days are t = 1..60, where t = 60 is today so far.</li>"
        "<li>x_i is the vector of 61 features of stock i, and s_{i,t} the 8 channels of its day t. LN is layer normalisation, MHA multi-head attention, "
        "FFN a feed-forward block, and Drop dropout with probability 0.2.</li>"
        "<li>All weight matrices W, biases b and position vectors p are learned. The same ones are used for every stock.</li>"
        "</ul>",
        f'<div class="figure">{_sized(fig1, 100)}<div class="caption"><b>Figure 1.</b> Forward pass for one stock in a cross-section of N stocks. '
        "Blue boxes exist only in the GRU and transformer variants, and the orange box only in the two attention-across-stocks variants.</div></div>",
        "<h3>Equations</h3>",
        "<p><b>Step A: history encoder (GRU and transformer variants only).</b> For each stock separately, 60 days of 8 channels become 64 numbers u_i.</p>",
        "<p><i>GRU variant</i>, layers l = 1, 2, with the layer-0 input being the day's channels:</p>",
        eq("1", "h^{(l)}_{t} = GRU_{l}( h^{(l)}_{t-1} , h^{(l-1)}_{t} ),   h^{(0)}_{t} = s_{i,t},   u_{i} = h^{(2)}_{60}  ∈ ℝ^{64}"),
        "<p><i>Transformer variant:</i> each day becomes a token, two transformer layers let the days attend to each other, and the last day (today) is kept.</p>",
        eq("2", "z^{(0)}_{i,t} = W_{e} s_{i,t} + b_{e} + p_{t}     W_{e} ∈ ℝ^{64×8},  p_{t} ∈ ℝ^{64}"),
        eq("3", "Z′ = Z^{(l-1)} + MHA( LN( Z^{(l-1)} ) ),     Z^{(l)} = Z′ + FFN( LN( Z′ ) ),     l = 1, 2",
           "Z^{(l)} stacks the 60 day tokens of stock i. FFN is 64 → 128 → 64 with ReLU."),
        eq("4", "α^{m}_{t,t′} = softmax_{t′}( q^{m}_{t} · k^{m}_{t′} / √16 ),     output^{m}_{t} = Σ_{t′} α^{m}_{t,t′} v^{m}_{t′}",
           "Inside MHA, for each of 4 heads m of 16 numbers. Queries, keys and values are learned linear maps of the day tokens, so each day reads from all 60 days of the same stock."),
        eq("5", "u_{i} = z^{(2)}_{i,60}  ∈ ℝ^{64}"),
        f'<div class="figure">{_sized(fig2, 100)}<div class="caption"><b>Figure 2.</b> The two history encoders. Both read one stock\'s 60 days and keep only the output at the last day.</div></div>',
        "<p><b>Step B: join the features and the history, and process each stock.</b> This is the only place the 61 features enter the network.</p>",
        eq("6", "c_{i} = [ x_{i} ; u_{i} ]  ∈ ℝ^{125}",
           "Concatenation. For the MLP variants there is no u_i, so c_i = x_i ∈ ℝ^{61}."),
        eq("7", "g_{i} = Drop( GELU( W_{2} Drop( GELU( W_{1} c_{i} + b_{1} ) ) + b_{2} ) )  ∈ ℝ^{128}",
           "W_1 ∈ ℝ^{256×125} (256×61 for the MLP variants) and W_2 ∈ ℝ^{128×256}. After this step each stock is one vector of 128 numbers."),
        "<p><b>Step C: attention across stocks (two variants only).</b> The vectors of the N stocks of one cross-section are stacked, and each stock updates its vector using the others.</p>",
        eq("8", "G = [ g_{1} ; … ; g_{N} ]  ∈ ℝ^{N×128},     Ĝ = LN( G )"),
        eq("9", "Q^{m} = Ĝ W^{m}_{Q},     K^{m} = Ĝ W^{m}_{K},     V^{m} = Ĝ W^{m}_{V},     W^{m} ∈ ℝ^{128×32},  m = 1..4"),
        eq("10", "A^{m} = softmax( Q^{m} (K^{m})^{⊤} / √32 + M ),     M_{ij} = −∞ if slot j is padding, otherwise 0",
           "A^m is N × N. Entry (i, j) is how much stock i reads from stock j in head m, and each row sums to 1."),
        eq("11", "G′ = G + [ A^{1}V^{1} | … | A^{4}V^{4} ] W_{O},     W_{O} ∈ ℝ^{128×128}"),
        eq("12", "H = G′ + FFN( LN( G′ ) ),     h_{i} = row i of H",
           "FFN is 128 → 256 → 128 with ReLU. Without this step the vector is passed on unchanged, h_i = g_i."),
        f'<div class="figure">{_sized(fig3, 100)}<div class="caption"><b>Figure 3.</b> Attention across stocks, one layer. Left: the computation. '
        "Right: how to read the attention weights; the values shown are made up to illustrate the layout.</div></div>",
        "<p><b>Step D: output and loss.</b></p>",
        eq("13", "ŷ_{i} = W_{h} h_{i} + b_{h}  ∈ ℝ^{2}",
           "The first output forecasts the 1-day standardised excess return and the second the 5-day one. Only the first is used to trade."),
        eq("14", "L = Σ_{i,k} 1[ y_{i,k} known ] ( ŷ_{i,k} − y_{i,k} )² / Σ_{i,k} 1[ y_{i,k} known ]",
           "Squared error averaged over the known targets of all real (non-padded) stocks."),
        "<h3>What attention across stocks can and cannot do</h3>",
        "<ul>"
        "<li><b>No stock identity:</b> the network is given no ticker, sector, industry or market-cap input, no position encoding, and no correlation matrix. "
        "Stocks are an unordered set, so the result does not depend on their order. A stock can relate to others only through how similar or different their vectors g are.</li>"
        "<li><b>What it could learn is a hypothesis, not a finding.</b> Possible uses are comparing a stock with others in a similar state, or with the cross-sectional context. "
        "I have not inspected the attention weights, so I cannot say which relationships, if any, were learned. Because every feature is already a cross-sectional rank, "
        "each stock's inputs already carry its position within the cross-section.</li>"
        "<li><b>Evidence on whether it helps is mixed:</b> the results below are 2024 only, the year used for tuning, and the walk-forward was not run for the attention variants. Trained on all 12 decision times, the transformer with attention did worse than the plain one (section 6).</li>"
        "</ul>",
        evidence,
    ]
    out = []
    for part in parts:
        is_text = part.startswith(("<p>", "<ul>", "<h2>", "<h3>"))
        out.append(_prose(part) if is_text else part)
    return "\n".join(out) + "\n"

FIGS = Path(sys.argv[2]).parent / "figs"
ARCH_SECTION = arch_section((FIGS / "fig1.svg").read_text(), (FIGS / "fig2.svg").read_text(), (FIGS / "fig3.svg").read_text(), table)


ALL_TIMES_NOTES = '''<ul>
<li><b>Setup:</b> the same networks and settings as the 15:30-only versions, trained on all 12 decision times a day for 2010&ndash;2023 (42,023 cross-sections, with the 60-day history stored for every row), 4 epochs and 3 seeds, taking 59 and 67 minutes. The epoch was chosen by the 2024 rank correlation at 15:30, as before, and the mean best epoch was 3. Trading is unchanged: one rebalance a day at 15:30.</li>
<li><b>Plain transformer: a small gain.</b> Rank correlation at 15:30 rose from 0.0324 to 0.0348, the Sharpe of the top/bottom 10% book from 1.95 to 2.12, and its return from 9.4% to 12.3%, with lower turnover. One year of data cannot distinguish a gain of this size from noise.</li>
<li><b>Transformer with attention across stocks: worse.</b> Rank correlation fell from 0.0314 to 0.0266 and the Sharpe from 1.52 to 1.03. Its training loss ended lower than the plain transformer's (about 0.878 against 0.892) while its validation score was lower, which fits overfitting; I have not tested that explanation.</li>
<li><b>What is confounded:</b> the all-times runs used roughly 4,000 optimiser steps up to their best epoch, against roughly 660 for the 15:30-only transformer and 1,100 for its attention variant, so more rows and more optimisation are mixed together. Rows from different times of one day share the same stocks and the same next-day outcome, so they may be less informative than their number suggests.</li>
<li><b>Walk-forward:</b> the plain transformer was refitted each year on the eight years before it (3 epochs, 3 seeds) for 2018&ndash;2023 (section 7). It averaged a Sharpe of 0.67, below LightGBM's 0.94 and level with the other neural models, so the 2024 gain (Sharpe 2.12) did not carry over. The attention variant was not walked forward. The MLP and GRU walk-forwards used 15:30-only data and the 15:30-only transformer was not walked forward, so there is no matched walk-forward comparison of all 12 times against 15:30 only.</li>
</ul>'''
ALL_TIMES = ""
_all_times_path = models / "all_times_results.json"
if _all_times_path.exists():
    _res = json.loads(_all_times_path.read_text())
    _rows = []
    for _name, _r in _res.items():
        _q, _k = _r["quantile"], _r["rank"]
        _rows.append([_name, f'{_r["ic_1530"]:.4f}', f'{_r["ic_all_times"]:.4f}', f'{_q["sharpe"]:.2f}', f'{_q["return_pct"]:.1f}%',
                      f'{_k["sharpe"]:.2f}', f'{_k["return_pct"]:.1f}%', f'{_q["max_drawdown_pct"]:.1f}%'])
    ALL_TIMES = ("<h3>Transformers trained on all 12 decision times a day</h3>"
                 + table(["Model", "Rank corr. at 15:30", "Rank corr. at all 12 times", "Sharpe, top/bottom 10%", "Return", "Sharpe, rank-weighted", "Return", "Max drawdown"],
                         _rows, "num wide") + ALL_TIMES_NOTES)


BETA_SECTION = ""
_beta_path = models / "beta_diagnostic.json"
if _beta_path.exists():
    _b = json.loads(_beta_path.read_text())
    _labels = [("buy_and_hold", "Buy and hold (check)"), ("daily_reversal_5", "5-day reversal rule (baseline)"), ("ridge/daily_half_quantile", "Ridge regression"),
               ("gbdt/daily_half_quantile", "LightGBM"), ("transformer_all/daily_half_quantile", "Transformer, all 12 times")]
    _labels = [(k, v) for k, v in _labels if k in _b]
    _years = ["2018", "2019", "2020", "2021", "2022", "2023", "2024", "all"]
    _beta_rows = [[v] + [f'{_b[k][y]["beta"]:.2f}' if y in _b[k] else "" for y in _years] for k, v in _labels]
    _split_rows = [[v, _b[k]["all"]["days"], f'{_b[k]["all"]["total_pct"]:.1f}', f'{_b[k]["all"]["market_pct"]:.1f}', f'{_b[k]["all"]["residual_pct"]:.1f}',
                    f'{100 * _b[k]["all"]["market_pct"] / _b[k]["all"]["total_pct"]:.0f}%', f'{_b[k]["all"]["r2"]:.2f}'] for k, v in _labels if k != "buy_and_hold"]
    _dd_rows = []
    for _y in ("2020", "2021"):
        for k, v in _labels:
            if k != "buy_and_hold" and _y in _b[k]:
                r = _b[k][_y]
                _dd_rows.append([_y, v, f'{r["dd_drawdown_pct"]:.1f}', f'{r["dd_from"]} to {r["dd_to"]}', f'{r["dd_market_move_pct"]:.1f}',
                                 f'{r["dd_pnl_market_pct"]:.1f}', f'{r["dd_pnl_residual_pct"]:.1f}'])
    BETA_SECTION = (
        "<h2>8. Market exposure of the book</h2>"
        "<p><b>What was measured.</b> The realised beta of a strategy is the slope of its daily P&amp;L (as a fraction of capital) on the equal-weight average daily return "
        "of the stocks in the data, estimated by regression for each year and pooled over 2018&ndash;2024. The 2018&ndash;2023 columns use the walk-forward refits and the 2024 column "
        "the models tuned on 2024. A buy-and-hold book is included as a check; its beta should be near 1.</p>"
        "<div class='note'><b>How to read this section.</b> The split is an after-the-fact statistical attribution from a one-factor regression on a market proxy. It does not show that market moves "
        "caused exactly those profits. The part &ldquo;not explained by the market&rdquo; is only that: it can include genuine stock-selection skill, exposure to other factors (such as size, value, momentum, sector or volatility), "
        "transaction costs, omitted risks and luck. The two summary measures also answer different questions. The share attributed to the market compares cumulative P&amp;L, "
        "including the effect of the market's average drift. R&sup2; is the fraction of day-to-day P&amp;L variation the market explains. They can differ widely: the 5-day reversal rule has 92% of its P&amp;L attributed to the market "
        "but an R&sup2; of only 0.09.</div>"
        + table(["Beta", "2018", "2019", "2020", "2021", "2022", "2023", "2024", "Pooled"], _beta_rows, "num")
        + "<ul>"
        "<li><b>The measurement works:</b> buy and hold has a beta of 0.89 to 1.00 and an R&sup2; of 0.96 or more in every year.</li>"
        "<li><b>The book carries a small positive market exposure:</b> pooled beta 0.14 for LightGBM, 0.22 for ridge and 0.11 for the 5-day reversal rule. A 1% market move "
        "moves the book by about 0.1% to 0.2% of capital. The market explains only 17% to 23% of the day-to-day variation in P&amp;L (pooled R&sup2;), so most of the day-to-day variation is not explained by the market.</li>"
        "<li><b>It varies by year:</b> LightGBM from 0.05 (2022) to 0.27 (2021), ridge from 0.07 (2019) to 0.39 (2021).</li>"
        "</ul>"
        "<h3>How much of the P&amp;L the regression attributes to market exposure</h3>"
        "<p>Pooled 2018&ndash;2024, as percentage points of capital summed over the years (the transformer row covers 2018&ndash;2023 only, so its totals are over fewer days). &ldquo;Attributed to market&rdquo; is beta times the market's return over the same days; &ldquo;not explained&rdquo; is everything else.</p>"
        + table(["Strategy", "Days", "Total P&amp;L", "Attributed to market", "Not explained by market", "Share attributed to market", "R&sup2;"], _split_rows, "num")
        + "<ul>"
        "<li><b>A large part of the profit is attributed to market exposure.</b> 29% of LightGBM's P&amp;L (14.5 of 49.3 points) and 55% of ridge's (22.3 of 40.3).</li>"
        "<li><b>The 5-day reversal baseline's P&amp;L is almost entirely attributed to market exposure:</b> 92% of it (11.5 of 12.6 points), leaving 1.0 point unexplained. For the models the unexplained part is much larger (34.8 points for LightGBM, 18.0 for ridge). That part is consistent with stock-selection skill but does not prove it.</li>"
        "<li><b>The attributed market gains reflect a mostly rising market:</b> the proxy rose in 5 of the 7 years. In the two down years (2018 and 2022) the exposure cost LightGBM about 0.5 points a year and ridge 0.7 and 2.6 points.</li>"
        "<li><b>The all-times transformer (walk-forward 2018&ndash;2023 only, so its row covers fewer years)</b> has a pooled beta of 0.11 and an R&sup2; of 0.09; 9.7 of its 23.6 points of P&amp;L (41%) are attributed to the market. Its yearly betas range from &minus;0.01 (2023) to 0.26 (2022), and in its worst fall of 2022 (12.9%, January to June) 4.8 points are attributed to the market and 8.0 are not explained by it.</li>"
        "<li><b>The market proxy is approximate.</b> It is the average of this dataset's own stocks, not a published index, and the dataset has survivorship bias, so its level is uncertain. "
        "The betas depend only on how the P&amp;L moves with it.</li>"
        "</ul>"
        "<h3>How much of the worst drawdowns does the regression attribute to the market?</h3>"
        "<p>Each year's largest peak-to-trough fall of cumulative P&amp;L, with the P&amp;L over those days split into the part attributed to market exposure (that year's beta times the market's return) and the part not explained by it. "
        "All figures are % of capital; the market move is the sum of the daily returns of the proxy over the window.</p>"
        + table(["Year", "Strategy", "Drawdown", "Window", "Market move", "P&amp;L attributed to market", "P&amp;L not explained by market"], _dd_rows, "num wide")
        + "<ul>"
        "<li><b>2020: the market accounts for part of it.</b> LightGBM's worst fall, 16.5%, ran from 2 January to 18 March while the market proxy fell 36.2%. The regression attributes 6.5 points of it to market exposure and leaves 10.0 unexplained. "
        "For ridge, 8.9 of its 26.4% fall is attributed to the market and 17.5 is not. So about a third to 40% of the 2020 drawdown is attributed to market exposure.</li>"
        "<li><b>2021: the market accounts for little of it.</b> During LightGBM's worst fall in 2021 (15 April to 20 December) the market rose 9.4% and the attributed market effect was +2.5 points, while the unexplained part lost 8.1. Over the whole year the attributed market effect was +7.7 points and the unexplained part &minus;9.2.</li>"
        "<li><b>Implication:</b> on this attribution, beta-neutral sizing would have cut the 2020 drawdown by roughly a third, but would not have prevented the 2021 loss, and it would give up the attributed market contribution in rising years "
        "(on average about 2 points a year for LightGBM). It is a risk and return trade-off, not a fix for the weak years.</li>"
        "<li><b>Limits:</b> a single market factor; t-statistics are plain regression values without a correction for autocorrelation; beta is measured on P&amp;L and not on positions; and each year's beta is estimated from that year alone.</li>"
        "</ul>"
    )


WINDOW_SECTION = ""
_window_path = models / "window_tests.json"
if _window_path.exists():
    _w = json.loads(_window_path.read_text())
    _names = {"lightgbm": "LightGBM", "ridge": "Ridge"}
    _t1 = []
    for _m in ("lightgbm", "ridge"):
        for _kind, _label in (("frozen", "frozen, fitted on 2010&ndash;2018"), ("rolling", "refitted each year on the prior 8 years")):
            _d = _w[_kind][_m]
            _vals = [_d[y]["ic_1530"] for y in ("2020", "2021", "2022", "2023", "2024")]
            _t1.append([f"{_names[_m]}, {_label}"] + [f"{v:.4f}" for v in _vals] + [f"{sum(_vals) / len(_vals):.4f}"])
    _t2 = []
    for _variant, _d in _w["windows"].items():
        for _m in ("lightgbm", "ridge"):
            _x = _d[_m]
            _vals = [_x[y]["ic_1530"] if y in _x else None for y in ("2022", "2023", "2024")]
            _late = [v for v in _vals[1:] if v is not None]
            _t2.append([_variant[0].upper() + _variant[1:], _names[_m]] + [f"{v:.4f}" if v is not None else "" for v in _vals]
                       + [f"{sum(_late) / len(_late):.4f}", f'{_x["2024"]["rows"]:,}'])
    WINDOW_SECTION = (
        "<h2>10. Does older data help?</h2>"
        "<p>Prompted by the view that data from before 2020 no longer helps predict the market. Two tests on the 1-day forecast with ridge and LightGBM, scored by the rank correlation between the forecast "
        "and the realised next-day excess return at the 15:30 decision time. Training rows stop on 20 December of each training year, the year before the test year is used only to stop LightGBM early, "
        "and the test year is never used for fitting or stopping.</p>"
        "<h3>Test 1: models frozen on pre-2019 data</h3>"
        "<p>Models fitted once on 2010&ndash;2018 (stopped early on 2019) and scored on each later year without refitting, against models refitted every year.</p>"
        + table(["Rank correlation at 15:30", "2020", "2021", "2022", "2023", "2024", "Mean"], _t1, "num wide")
        + "<ul>"
        "<li><b>The frozen models held up.</b> A model that never saw anything after 2018 scored about the same in 2024 as one refitted on 2015&ndash;2022, and on average over 2020&ndash;2024 the two were level "
        "(LightGBM 0.0182 against 0.0190, ridge 0.0180 against 0.0176). Refitting won in some years and lost in others (2021 for both models, and 2022 for ridge).</li>"
        "<li><b>This is not a test of post-2020 data alone:</b> the refitted models' eight-year windows still include years before 2020 for every test year up to 2024. It shows that fresh data added little beyond the old.</li>"
        "</ul>"
        "<h3>Test 2: training windows and recency weighting</h3>"
        "<p>LightGBM and ridge fitted on windows starting in different years, and on all data from 2010 with recent years weighted more (the weight halves every 4 or 2 years of age). "
        "Windows starting in 2020 need at least two training years, so they cover 2023 and 2024 only.</p>"
        + table(["Training data", "Model", "2022", "2023", "2024", "Mean 2023&ndash;24", "Rows, 2024 fit"], _t2, "num wide")
        + "<ul>"
        "<li><b>Training only on 2020 onward scored lowest for both models:</b> LightGBM 0.0133 against 0.0217 to 0.0231 for the other windows, and ridge 0.0200 against 0.0265 to 0.0293 (means over 2023&ndash;24).</li>"
        "<li><b>Starting in 2010 or 2016 made no visible difference</b> (LightGBM 0.0231 and 0.0228, ridge 0.0265 and 0.0268).</li>"
        "<li><b>Recency weighting gave no reliable gain.</b> LightGBM did not improve. Ridge was 0.002 to 0.003 higher over 2023&ndash;24, but its 2022 results went the other way, so I would not rely on it.</li>"
        "</ul>"
        "<h3>What this does and does not show</h3>"
        "<ul>"
        "<li><b>On this evidence, the view that pre-2020 data is useless is not supported for the 1-day forecast.</b> It could still hold for shorter horizons, other models or other feature sets, none of which were tested.</li>"
        "<li><b>Age and amount of data are still mixed.</b> The windows starting in 2020 are also much smaller (2.5 million rows against 11 million), and for 2023 hold only two training years once a validation year is set aside. "
        "Ridge has only 61 parameters, so size is unlikely to be the whole story for it, but this is untested. The denser-sampling test (test 3 in section 14) is meant to separate the two.</li>"
        "<li><b>Noise:</b> single-year t-statistics for the rank correlation are about 2 to 3 at 15:30, and under 1.5 in 2022, so differences of 0.003 or less cannot be distinguished. Only two to three test years were available, "
        "and the comparison uses rank correlation, not trading results.</li>"
        "</ul>"
    )


def _series_stats(rows):
    p = [v for _, v in sorted(rows)]
    n = len(p)
    mean = sum(p) / n
    sd = (sum((x - mean) ** 2 for x in p) / (n - 1)) ** 0.5
    cum = peak = dd = 0.0
    for x in p:
        cum += x
        peak = max(peak, cum)
        dd = max(dd, peak - cum)
    return mean / sd * 252 ** 0.5, 252 * mean / dd, 100 * dd / 1e7, sum(p) / 1e5


BN_SUBSECTION = ""
_bn_files = [models / "walk_forward_pnl.json", models / "walk_forward_pnl_daily_pnl.csv", data / "report_2024_bn.json"]
if BETA_SECTION and all(f.exists() for f in _bn_files):
    _wfb = json.loads(_bn_files[0].read_text())
    _by_strategy = {}
    for _r in csv.DictReader(_bn_files[1].open()):
        _by_strategy.setdefault(_r["strategy"], []).append((_r["date"], float(_r["pnl"])))
    _y = ["2018", "2019", "2020", "2021", "2022", "2023"]
    _bn_rows = []
    for _m, _name in (("gbdt", "LightGBM"), ("ridge", "Ridge")):
        for _suffix, _label in (("", "dollar-neutral"), ("_bn", "beta-neutral")):
            _k = f"{_m}/daily_half_quantile{_suffix}"
            _sh, _ca, _dd, _tot = _series_stats(_by_strategy[_k])
            _bn_rows.append([f"{_name}, {_label}", f'{sum(_wfb[_k][y]["sharpe"] for y in _y) / 6:.2f}', f'{sum(_wfb[_k][y]["return_pct"] for y in _y) / 6:.1f}%',
                             f"{_tot:.1f}", f"{_sh:.2f}", f"{_ca:.2f}", f"{_dd:.1f}%", f'{_wfb[_k]["2020"]["max_drawdown_pct"]:.1f}%', f'{_b[_k]["all"]["beta"]:.2f}'])
    _t24 = json.loads(_bn_files[2].read_text())
    _rows24 = []
    for _m, _name in (("ridge", "Ridge"), ("gbdt", "LightGBM"), ("mlp", "MLP"), ("transformer", "Transformer (15:30 only)"), ("blend_gbdt_mlp", "Blend: LightGBM + MLP")):
        _a, _c = _t24[f"{_m}_q_plain"], _t24[f"{_m}_q_bn"]
        _rows24.append([_name, f'{100 * _a["return_on_capital"]:.1f}%', f'{100 * _c["return_on_capital"]:.1f}%', f'{_a["sharpe_annualized"]:.2f}', f'{_c["sharpe_annualized"]:.2f}',
                        f'{_a["calmar"]:.2f}', f'{_c["calmar"]:.2f}'])
    _ys = ["2018", "2019", "2020", "2021", "2022", "2023"]
    _gl = []
    for _title, _field in (("Sharpe", "sharpe"), ("Return on capital", "return_pct"), ("Max drawdown", "max_drawdown_pct")):
        _suffix = "" if _field == "sharpe" else "%"
        for _k, _tag in (("gbdt/daily_half_quantile", "dollar-neutral"), ("gbdt/daily_half_quantile_bn", "beta-neutral")):
            _v = [_wfb[_k][y][_field] for y in _ys]
            _fmt = "{:.2f}" if _field == "sharpe" else "{:.1f}"
            _gl.append([f"{_title}, {_tag}"] + [(_fmt.format(x) + _suffix) for x in _v] + [("<b>" + _fmt.format(sum(_v) / 6) + _suffix + "</b>")])
    for _k, _tag in (("gbdt/daily_half_quantile", "dollar-neutral"), ("gbdt/daily_half_quantile_bn", "beta-neutral")):
        _v = [_b[_k][y]["beta"] for y in _ys]
        _gl.append([f"Realised beta, {_tag}"] + [f"{x:.2f}" for x in _v] + ["<b>" + f"{sum(_v) / 6:.2f}" + "</b>"])
    _lgbm_year_table = (
        "<p><b>LightGBM, beta-neutral, year by year.</b> This is the book with the best Sharpe of the six candidates on 2025 (2.08, section 9). "
        "Walk-forward over 2018&ndash;2023, each year refitted on the prior eight years.</p>"
        + table(["LightGBM, top/bottom 10% book"] + _ys + ["Mean"], _gl, "num")
    )
    BN_SUBSECTION = (
        "<h3>Beta-neutral sizing</h3>"
        "<p><b>What was tried.</b> The same books with the two sides rescaled each day so that the book's net beta is about zero, using each stock's 60-day beta against the same equal-weight market. "
        "The long side is multiplied by a and the short side by 2 &minus; a, where a = 2 &times; (short-side beta) / (long-side beta + short-side beta), limited to between 0.5 and 1.5. "
        "This makes the book neutral to the market in the beta sense, but not in dollars: it holds more short than long dollars when the long side has the higher beta. "
        "Ridge and LightGBM were run through the 2018&ndash;2023 walk-forward and the tuned models on 2024.</p>"
        + table(["Top/bottom 10% book, walk-forward 2018&ndash;2023", "Mean yearly Sharpe", "Mean yearly return", "Total P&amp;L, % of capital", "Sharpe, continuous", "Calmar, continuous", "Max drawdown, continuous", "2020 drawdown", "Realised beta, pooled 2018&ndash;24"],
                _bn_rows, "num wide")
        + _lgbm_year_table
        + "<ul>"
        "<li><b>The neutralising works:</b> the pooled realised beta falls from 0.14 to 0.03 for LightGBM and from 0.22 to 0.04 for ridge. By year the neutral books sit between &minus;0.03 and 0.12, not exactly zero because betas are estimated. Their R&sup2; against the market drops to 0.01.</li>"
        "<li><b>Drawdowns fall sharply:</b> over the continuous 2018&ndash;2023 series from 16.7% to 11.1% for LightGBM and from 26.7% to 14.6% for ridge. The 2020 fall shrinks from 16.5% to 7.1% and from 26.4% to 12.3%.</li>"
        "<li><b>Calmar and Sharpe improve for both models</b> over the continuous series (Calmar 0.36 to 0.46 and 0.19 to 0.40; Sharpe 0.80 to 0.86 and 0.50 to 0.74). Total P&amp;L fell for LightGBM (36.3 to 30.7 points of capital) and rose for ridge (30.2 to 34.8).</li>"
        "<li><b>It is not better every year.</b> LightGBM's Sharpe fell in 2021 (&minus;0.19 to &minus;0.69) and 2022 (0.82 to 0.03). Averaging the yearly Sharpes, LightGBM is level (0.94 against 0.90) and ridge improves (0.65 to 0.84).</li>"
        "<li><b>The market-attributed part is not the whole change.</b> Pooled over 2018&ndash;2024, LightGBM's P&amp;L attributed to the market fell from 14.5 to 3.0 points while the unexplained part barely moved (34.8 to 33.1). "
        "For ridge the attributed part fell from 22.3 to 4.2 and the unexplained part rose from 18.0 to 34.0.</li>"
        "</ul>"
        "<p>On 2024, with the models tuned on that year, the neutral version did worse for most models:</p>"
        + table(["2024, top/bottom 10% book", "Return, dollar-neutral", "Return, beta-neutral", "Sharpe, dollar-neutral", "Sharpe, beta-neutral", "Calmar, dollar-neutral", "Calmar, beta-neutral"], _rows24, "num wide")
        + "<ul>"
        "<li>LightGBM, ridge, the transformer and the blend earned less when neutralised, and the MLP about the same. The dollar-neutral books' market-attributed part in 2024 was only 3.0 (LightGBM) and 2.3 (ridge) points, "
        "which is smaller than the fall in return, so more than the market exposure was removed. I have not investigated why.</li>"
        "<li><b>Reading:</b> the evidence is mixed. Beta-neutral sizing clearly cuts drawdowns and improves Calmar over 2018&ndash;2023, but it does not consistently raise returns, and on 2024 it lowered them. "
        "Whether to carry it into the 2025 comparison is open. Adding it would double the number of candidates compared on 2025.</li>"
        "</ul>"
    )
    BETA_SECTION += BN_SUBSECTION


SELECT_2025 = ""
_sel_path = models / "comparison_2025.json"
if _sel_path.exists():
    _sel = json.loads(_sel_path.read_text())
    _names = [("gbdt/daily_half_quantile", "LightGBM"), ("gbdt/daily_half_quantile_bn", "LightGBM, beta-neutral"), ("gbdt+mlp/daily_half_quantile", "Blend: LightGBM + MLP"),
              ("gbdt+mlp/daily_half_quantile_bn", "Blend, beta-neutral"), ("ridge/daily_half_quantile", "Ridge"), ("ridge/daily_half_quantile_bn", "Ridge, beta-neutral"),
              ("daily_reversal_5", "5-day reversal rule (baseline)"), ("buy_and_hold", "Buy and hold, month-end flat")]
    _rows25 = []
    for _k, _label in _names:
        _m = _sel["rows"][_k]
        _rows25.append([_label, f'${_m["pnl"] / 1e6:.2f}M', f'{_m["return_pct"]:.1f}%', f'{_m["return_on_exposure_pct"]:.1f}%', f'{_m["sharpe"]:.2f}', f'{_m["calmar"]:.2f}',
                        f'{_m["max_drawdown_pct"]:.1f}%', f'{_m["turnover"]:.2f}', f'{_sel["betas"][_k]:.2f}'])
    SELECT_2025 = (
        "<h2>9. Comparison on 2025 (selection year)</h2>"
        "<p>2025 was kept untouched until this comparison. The protocol was fixed before the run, and the six candidates below were the only ones in it; six further variants were run on 2025 afterwards for information (see the end of this section). <b>No model, strategy, tuning step or result in this report used 2026 data.</b> Ingestion separated the 2026 files from the rest. After the models were packaged, their owner ran the three packaged LightGBM models over 2026 once and changed nothing afterwards; that run is not reported here.</p>"
        "<ul>"
        "<li><b>Candidates:</b> ridge, LightGBM and the LightGBM + MLP blend, each as the dollar-neutral and the beta-neutral top/bottom 10% book (six in all), traded once a day at 15:30 with half the gap per rebalance.</li>"
        "<li><b>Recipe:</b> the same as the 2018&ndash;2023 walk-forward. Each model was refitted on the eight years before 2025 (2017&ndash;2024), with LightGBM's 15 trees, the MLP's 6 epochs, ridge's penalty of 0.1 and every other setting as tuned on 2024.</li>"
        "<li><b>Rule:</b> the highest annualized Sharpe on 2025 wins. If the top two are within 0.3, the plain LightGBM book is chosen, because it has the best walk-forward record and is the simplest.</li>"
        "<li><b>Check:</b> 2023 was rerun alongside and reproduced the earlier walk-forward Sharpe values exactly.</li>"
        "</ul>"
        + table(["2025, top/bottom 10% book, $10M", "P&amp;L", "Return on capital", "Return on exposure", "Sharpe", "Calmar", "Max drawdown", "Turnover / day", "Realised beta"], _rows25, "num wide")
        + "<ul>"
        "<li><b>Every candidate was profitable:</b> returns of 14.5% to 17.2%, Sharpe 1.38 to 2.08, maximum drawdowns of 5.5% to 9.9%. The 5-day reversal baseline made 1.3% (Sharpe 0.15). Buy and hold under the month-end rule returned 15.5% "
        "with a Sharpe of 0.88 and an 18.8% drawdown, so the long/short books matched its return with roughly half the drawdown or less.</li>"
        "<li><b>Beta-neutral versions did better on risk measures for all three models:</b> higher Sharpe (2.08 against 1.69 for LightGBM, 1.72 against 1.55 for the blend, 1.79 against 1.38 for ridge), higher Calmar and smaller drawdowns. "
        "Returns were higher for LightGBM (17.2% against 16.0%) and ridge (15.8% against 15.2%) and lower for the blend (14.5% against 16.5%). Realised beta fell from 0.14&ndash;0.24 to between &minus;0.06 and &minus;0.03. "
        "This agrees with the 2018&ndash;2023 walk-forward, where drawdowns also fell, but 2024 went the other way.</li>"
        "<li><b>The MLP blend did not beat LightGBM alone</b> (Sharpe 1.55 against 1.69).</li>"
        "<li><b>What the rule selects:</b> the top two books are LightGBM beta-neutral (2.08) and ridge beta-neutral (1.79). They differ by 0.29, inside the 0.3 band, so the rule picks plain LightGBM, which ranks fourth on Sharpe (1.69). "
        "The margin is thin: a gap of 0.31 would have selected beta-neutral LightGBM.</li>"
        "<li><b>How much this settles:</b> little. It is one year, and the standard error of a one-year Sharpe is roughly 1, so the six books cannot be told apart reliably. What it does show is that every candidate held up out of sample.</li>"
        "<li><b>A later check on the same year:</b> the three packaged LightGBM models (original, tuned and Huber) were run on 2025 once, fixed beforehand, and scored Sharpe 1.70, 1.62 and 1.43, again profitable and again not separable (Appendix D).</li>"
        "</ul>"
    )


_sd = data
_w_all = json.loads((models / "walk_forward_pnl.json").read_text())
_b24 = json.loads((_sd / "report_2024_bn.json").read_text())
_h24 = json.loads((_sd / "report_2024_bh.json").read_text())
_c25 = json.loads((models / "comparison_2025.json").read_text())["rows"]


def _wf_mean(key, field):
    return sum(_w_all[key][y][field] for y in ["2018", "2019", "2020", "2021", "2022", "2023"]) / 6


_summary_rows = []
for _label, _k24, _src24, _kwf, _k25 in (
    ("LightGBM, dollar-neutral (selected)", "gbdt_q_plain", _b24, "gbdt/daily_half_quantile", "gbdt/daily_half_quantile"),
    ("LightGBM, beta-neutral (alternative)", "gbdt_q_bn", _b24, "gbdt/daily_half_quantile_bn", "gbdt/daily_half_quantile_bn"),
    ("5-day reversal rule (baseline)", "daily_reversal_5", _h24, "daily_reversal_5", "daily_reversal_5"),
    ("Buy and hold, month-end flat", "buy_and_hold", _h24, "buy_and_hold", "buy_and_hold"),
):
    _a, _c = _src24[_k24], _c25[_k25]
    _summary_rows.append([_label, f'{_a["sharpe_annualized"]:.2f}', f'{100 * _a["return_on_capital"]:.1f}%', f'{_wf_mean(_kwf, "sharpe"):.2f}', f'{_wf_mean(_kwf, "return_pct"):.1f}%',
                          f'{_c["sharpe"]:.2f}', f'{_c["return_pct"]:.1f}%', f'{_c["max_drawdown_pct"]:.1f}%', f'{_c["calmar"]:.2f}'])

SUMMARY_HTML = (
    "<h2>1. Summary</h2>"
    "<h3>Selected candidate</h3>"
    "<p><b>LightGBM, traded as a dollar-neutral long/short book.</b> A LightGBM model forecasts each stock's next-day excess return from 61 features. Once a day, at 15:30, the book goes long the top 10% "
    "and short the bottom 10% of forecasts, sized by inverse volatility, and moves half the way to the new target each time. Everything is closed at each month end, and each trade costs 1 bp. "
    "Its settings were tuned on 2024, and it was selected on 2025 by a rule fixed beforehand (section 9).</p>"
    "<p><b>Close alternative:</b> the same model with the book's market exposure neutralised (&ldquo;beta-neutral&rdquo;). It scored higher on 2025 (Sharpe 2.08 against 1.69) with a smaller drawdown, "
    "but one year cannot separate the two, and it did worse on 2024. The choice of headline between them is still open.</p>"
    "<p><b>2026.</b> No model, strategy or setting here was built, tuned or selected using 2026. After the LightGBM models were packaged, their owner ran them over 2026 once and changed nothing afterwards; those results are not reported here. The neural models have not been run on 2026.</p>"
    "<p><b>Hand-over.</b> The code is in a standalone repository with a README and checks, together with three packaged LightGBM models (the rule's choice, a version tuned on 2024 and a Huber version), seven older networks and two refitted MLPs (Appendix E).</p>"
    + table(["Top/bottom 10% books, $10M, after 1 bp costs", "2024 Sharpe", "2024 return", "2018&ndash;23 mean Sharpe", "2018&ndash;23 mean return", "2025 Sharpe", "2025 return", "2025 max drawdown", "2025 Calmar"],
            _summary_rows, "num wide")
    + "<p class='caption'>2024 is the tuning year, so its numbers are optimistic. The 2018&ndash;2023 columns refit each model every year on the prior eight years with settings fixed on 2024, a fairer guide. "
      "2025 is the selection year and was used for the pre-set comparison (columns for the retuned variants were run on it afterwards, for information; section 9). Sharpe is annualized, and returns are on $10M of capital.</p>"
    "<h3>How we got there</h3>"
    "<ol>"
    "<li><b>Built and checked the simulator</b> (section 4). Orders fill at the close of the bar after the decision, each trade costs 1 bp, and positions are closed at each month end. "
    "Sanity strategies (do nothing, random, a cheating oracle, buy and hold) behave as they should, and 33 automated tests pass.</li>"
    "<li><b>Tried simple rules first</b> (section 5). Every intraday rule lost to costs. Only a 5-day reversal rule cleared them, and only just.</li>"
    "<li><b>Tuned models on 2024</b> (sections 3 and 6). Ridge, LightGBM and neural networks (an MLP, a GRU and transformers, with and without attention across stocks) were tried at four forecast horizons and many trading settings. "
    "A 1-day forecast, traded once a day, was the only setup that paid after costs. Richer features roughly doubled forecast quality (Appendix A).</li>"
    "<li><b>Checked on earlier years with a walk-forward</b> (section 7). Each model was refitted every year on the prior eight years and traded on 2018&ndash;2023. LightGBM had the best mean Sharpe (0.94). "
    "The neural networks, including a transformer trained on all 12 decision times a day, did not beat it.</li>"
    "<li><b>Measured market exposure and tried beta-neutral variants</b> (section 8). The books carry a small positive beta (0.14 for LightGBM). Neutralising it cut drawdowns sharply and raised Calmar over 2018&ndash;2023, "
    "but did not consistently raise returns, and it lowered them on 2024. LightGBM was also retuned separately for each book on 2024, in two ways. The retunes did not hold up on the earlier years, so the original settings stand (Appendix C).</li>"
    "<li><b>Compared six finalists on 2025</b> (section 9): ridge, LightGBM and a LightGBM + MLP blend, each dollar-neutral and beta-neutral, refitted on 2017&ndash;2024 with a selection rule fixed beforehand. "
    "All six were profitable (returns 14.5% to 17.2%, Sharpe 1.38 to 2.08). The rule picked plain LightGBM.</li>"
    "<li><b>Tested later variants against that choice</b> (Appendix D). A LightGBM tuned on 2024 by AUC, a Huber-objective version and the best MLP variants looked better than the original on 2018&ndash;2023, but no difference is statistically resolved, "
    "and on a single run on 2025 the original had the highest Sharpe (1.70, against 1.62 for the tuned and 1.43 for the Huber version). The pre-set choice stands.</li>"
    "<li><b>Packaged the models and code for hand-over</b> (Appendix E).</li>"
    "</ol>"
    "<h3>Other findings</h3>"
    "<ul>"
    "<li><b>Older data still helps</b> (section 10). Models frozen on 2010&ndash;2018 predicted about as well through 2024 as models refitted every year, and training only on 2020 onward scored lowest. "
    "The view that pre-2020 data is useless is not supported for the 1-day forecast.</li>"
    "<li><b>Part of the P&amp;L is market exposure</b> (section 8). A one-factor regression attributes 29% of LightGBM's and 55% of ridge's 2018&ndash;2024 P&amp;L to the market, and almost all of the 5-day reversal baseline's.</li>"
    "<li><b>Intraday trading did not pay</b> at 1 bp in the settings tried (sections 3 and 5).</li>"
    "<li><b>Why the networks trail LightGBM (Appendix D).</b> Over 2018&ndash;2023 overall forecast quality is the same for all models (rank correlation 0.016 to 0.017). "
    "The gap is in the dollar spread of the traded tails (9.0 bp a day for LightGBM, 5.7 to 8.2 for the networks) and is not statistically resolved. "
    "Six alternative losses on the MLP gave no resolved improvement. A Huber objective on LightGBM improved rank quality on 2018&ndash;2023 (AUC +0.0074 against tuned squared error, 5 of 6 years) with dollar results level, but the lead did not repeat on a single run on 2025, so it is not a candidate. No Sharpe difference between LightGBM variants has an interval excluding zero. Magnitude features, all-times training, a residual MLP and a TCN each narrow the MLP's dollar gap somewhat but none is resolved against the plain MLP or LightGBM, and the gains do not combine. Correlation-based peer, cluster and lead-lag features, and trading at a different time of day, also gave nothing resolved. "
    "For scale, a model with perfect next-day knowledge would make roughly 500&ndash;850% a year on the same book.</li>"
    "</ul>"
    "<h3>Honest admissions and limits</h3>"
    "<ul>"
    "<li><b>The 2024 numbers are optimistic.</b> LightGBM's tree count, the neural networks' stopping epochs and the trading settings were all chosen on 2024. The walk-forward (mean Sharpe 0.94 and 6.0% a year for LightGBM) is the fairer guide, and 2025 gave 1.69 and 16.0%.</li>"
    "<li><b>2025 cannot separate the candidates.</b> It is one year, and the standard error of a one-year Sharpe is roughly 1. The selection rule's margin was 0.29 against a threshold of 0.3, and it chose a book that ranked fourth on Sharpe.</li>"
    "<li><b>The unexplained part of the P&amp;L is not proof of skill.</b> The market attribution is a one-factor, after-the-fact regression. What it leaves unexplained can include stock-selection skill, other factor exposures, costs, omitted risks and luck.</li>"
    "<li><b>The neural networks did not earn their complexity.</b> Their walk-forward mean Sharpe was 0.64 to 0.68 against 0.94 for LightGBM, and their results vary a lot between seeds.</li>"
    "<li><b>Data and modelling limits</b> (section 13): the 419 tickers carry survivorship bias; dividends, borrow costs and short-sale limits are not modelled; the split list was checked from memory, not against a corporate-actions source; "
    "a minute with no trade keeps the last price; and results are for $10M with no market impact beyond the 1 bp cost.</li>"
    "<li><b>2025 was used three times, so it is a check and not a clean holdout.</b> First for the pre-set comparison of six finalists that chose the strategy; then, for information, for six retuned or cross-combined variants; and last for one run of the three packaged LightGBM models, with the models and settings fixed beforehand and nothing chosen from the result (section 9, Appendix D).</li>"
    "<li><b>2026 was looked at once</b> for the packaged LightGBM models, after packaging and with nothing changed afterwards; no numbers from it are in this report. Choosing among models by it would spend it.</li>"
    "<li><b>Untested ideas</b> are listed in section 14.</li>"
    "</ul>"
)


APPENDIX_C = ""
_ac_files = [models / n for n in ("tune_bn.json", "tune_bn_mse.json", "walk_forward_tuned_bn.json", "walk_forward_tuned_mse.json", "walk_forward_m1_trading.json",
                                  "walk_forward_pnl.json", "comparison_2025.json", "walk_forward_pnl_daily_pnl.csv", "walk_forward_tuned_bn_daily_pnl.csv",
                                  "walk_forward_tuned_mse_daily_pnl.csv", "walk_forward_m1_trading_daily_pnl.csv")] + [data / "report_2024_bn.json", data / "report_2024_m1.json"]
if all(f.exists() for f in _ac_files):
    _tb, _tm = (json.loads((models / n).read_text()) for n in ("tune_bn.json", "tune_bn_mse.json"))
    _wtb, _wtm, _wm1, _wpn = (json.loads((models / n).read_text()) for n in ("walk_forward_tuned_bn.json", "walk_forward_tuned_mse.json", "walk_forward_m1_trading.json", "walk_forward_pnl.json"))
    _c25 = json.loads((models / "comparison_2025.json").read_text())["rows"]
    _b24, _m24 = json.loads((data / "report_2024_bn.json").read_text()), json.loads((data / "report_2024_m1.json").read_text())
    _ser = {}
    for _f in ("walk_forward_pnl_daily_pnl.csv", "walk_forward_tuned_bn_daily_pnl.csv", "walk_forward_tuned_mse_daily_pnl.csv", "walk_forward_m1_trading_daily_pnl.csv"):
        for _r in csv.DictReader((models / _f).open()):
            _ser.setdefault(_r["strategy"], []).append((_r["date"], float(_r["pnl"])))
    _yrs = ["2018", "2019", "2020", "2021", "2022", "2023"]

    def _from_report(m):
        return (m["sharpe_annualized"], 100 * m["return_on_capital"], 100 * m["max_drawdown"] / 1e7)

    def _from_stage(m):
        return (m["sharpe"], m["return_pct"], m["max_drawdown_pct"])

    _cols = [
        dict(wf=_wpn["gbdt/daily_half_quantile"], key="gbdt/daily_half_quantile", r24=_from_report(_b24["gbdt_q_plain"]), r25="gbdt/daily_half_quantile"),
        dict(wf=_wtb["gbdt_tuned_dollar"], key="gbdt_tuned_dollar", r24=_from_stage(_tb["stage2"][_tb["best_portfolio"]["dollar"]]), r25=None),
        dict(wf=_wtm["mse_dollar_retuned_trading"], key="mse_dollar_retuned_trading", r24=_from_stage(_tm["stage2"][_tm["best_portfolio"]["dollar"]]), r25=None),
        dict(wf=_wpn["gbdt/daily_half_quantile_bn"], key="gbdt/daily_half_quantile_bn", r24=_from_report(_b24["gbdt_q_bn"]), r25="gbdt/daily_half_quantile_bn"),
        dict(wf=_wtb["gbdt_tuned_bn"], key="gbdt_tuned_bn", r24=_from_stage(_tb["stage2"][_tb["best_portfolio"]["bn"]]), r25=None),
        dict(wf=_wtm["mse_bn_retuned_trading"], key="mse_bn_retuned_trading", r24=_from_stage(_tm["stage2"][_tm["best_portfolio"]["bn"]]), r25=None),
    ]
    _stat = [_series_stats(_ser[c["key"]]) for c in _cols]
    _v25_file = models / "variants_2025.json"
    _v25_all = json.loads(_v25_file.read_text()) if _v25_file.exists() else {}
    _v25_names = {1: "2. Dollar-neutral, Sharpe-retuned", 2: "3. Dollar-neutral, MSE-retuned", 4: "5. Beta-neutral, Sharpe-retuned", 5: "6. Beta-neutral, MSE-retuned"}

    def _v25_cell(i):
        m = _v25_all.get(_v25_names.get(i, ""))
        return f"{m['sharpe']:.2f} / {m['return_pct']:.1f}% / {m['max_drawdown_pct']:.1f}%<br>(run afterwards, for information)" if m else "not run"

    def _section(title):
        return [f"<b>{title}</b>"] + [""] * 6

    _rows = [
        _section("Model"),
        ["Training window (2024 model)", "2016&ndash;2023", "2016&ndash;2023", "2016&ndash;2023", "2016&ndash;2023", "2010&ndash;2023 (expanding)", "2016&ndash;2023"],
        ["Leaves / minimum rows per leaf", "31 / 2,000", "7 / 500", "63 / 8,000", "31 / 2,000", "7 / 500", "63 / 8,000"],
        ["Trees", "15", "50", "28", "15", "15", "28"],
        ["Learning rate; feature and row sampling; L2", "0.05; 0.7, 0.5; 10", "same", "same", "same", "same", "same"],
        ["Model chosen by", "start year by rank correlation, trees by early stopping on 2024 MSE", "2024 Sharpe of the book", "lowest 2024 validation MSE of 24 models", "as column 1", "2024 Sharpe of the book", "as column 3 (the same model)"],
        _section("Trading"),
        ["Fraction of the gap traded", "0.5", "1.0", "0.5", "0.5", "1.0", "1.0"],
        ["Stocks held (each side)", "10%", "10%", "20%", "10%", "10%", "5%"],
        ["Inverse-volatility weights", "yes", "yes", "no", "yes", "yes", "no"],
        ["Beta-scaling limit", "none", "none", "none", "0.5", "0.25", "0.25"],
        ["Settings tried", "3 start years, about 10 trading settings", "144", "24 models + 24 trading settings", "as column 1", "192", "24 models + 72 trading settings"],
        _section("2024 (tuning year): Sharpe / return / max drawdown"),
        ["2024"] + [f"{c['r24'][0]:.2f} / {c['r24'][1]:.1f}% / {c['r24'][2]:.1f}%" for c in _cols],
        _section("Walk-forward 2018&ndash;2023, Sharpe by year"),
    ]
    for _y in _yrs:
        _rows.append([_y] + [f"{c['wf'][_y]['sharpe']:.2f}" for c in _cols])
    _rows += [
        ["<b>Mean yearly Sharpe</b>"] + [f"<b>{sum(c['wf'][y]['sharpe'] for y in _yrs) / 6:.2f}</b>" for c in _cols],
        ["Mean yearly return"] + [f"{sum(c['wf'][y]['return_pct'] for y in _yrs) / 6:.1f}%" for c in _cols],
        ["Continuous series: Sharpe / Calmar / max drawdown"] + [f"{a:.2f} / {b:.2f} / {d:.1f}%" for a, b, d, _t in _stat],
        _section("2025: Sharpe / return / max drawdown"),
        ["2025"] + [(f"{_c25[c['r25']]['sharpe']:.2f} / {_c25[c['r25']]['return_pct']:.1f}% / {_c25[c['r25']]['max_drawdown_pct']:.1f}%" if c["r25"] else _v25_cell(i)) for i, c in enumerate(_cols)],
    ]
    _six = table(["", "1. Dollar-neutral, original", "2. Dollar-neutral, Sharpe-retuned", "3. Dollar-neutral, MSE-retuned", "4. Beta-neutral, original", "5. Beta-neutral, Sharpe-retuned", "6. Beta-neutral, MSE-retuned"],
                 _rows, "num wide split")

    _combos = [
        ("Dollar-neutral", "original", "M1 original model", _wpn["gbdt/daily_half_quantile"], "gbdt/daily_half_quantile", _from_report(_b24["gbdt_q_plain"])),
        ("Dollar-neutral", "original", "M3 MSE-chosen model", _wtm["mse_dollar_original_trading"], "mse_dollar_original_trading", _from_stage(_tm["stage2"]["dollar|quantile|0.1|0.5|True|n/a"])),
        ("Dollar-neutral", "column 3's", "M1 original model", _wm1["gbdt/trading_of_column_3"], "gbdt/trading_of_column_3", _from_report(_m24["m1_t3"])),
        ("Dollar-neutral", "column 3's", "M3 MSE-chosen model", _wtm["mse_dollar_retuned_trading"], "mse_dollar_retuned_trading", _from_stage(_tm["stage2"]["dollar|quantile|0.2|0.5|False|n/a"])),
        ("Beta-neutral", "original", "M1 original model", _wpn["gbdt/daily_half_quantile_bn"], "gbdt/daily_half_quantile_bn", _from_report(_b24["gbdt_q_bn"])),
        ("Beta-neutral", "original", "M3 MSE-chosen model", _wtm["mse_bn_original_trading"], "mse_bn_original_trading", _from_stage(_tm["stage2"]["bn|quantile|0.1|0.5|True|0.5"])),
        ("Beta-neutral", "column 6's", "M1 original model", _wm1["gbdt/trading_of_column_6"], "gbdt/trading_of_column_6", _from_report(_m24["m1_t6"])),
        ("Beta-neutral", "column 6's", "M3 MSE-chosen model", _wtm["mse_bn_retuned_trading"], "mse_bn_retuned_trading", _from_stage(_tm["stage2"]["bn|quantile|0.05|1.0|False|0.25"])),
    ]
    _rows2 = []
    for _book, _trade, _model, _d, _k, _r24 in _combos:
        _sh, _ca, _dd, _tot = _series_stats(_ser[_k])
        _s25 = {"gbdt/daily_half_quantile": _c25["gbdt/daily_half_quantile"]["sharpe"], "gbdt/daily_half_quantile_bn": _c25["gbdt/daily_half_quantile_bn"]["sharpe"],
                "gbdt/trading_of_column_3": (_v25_all.get("7. Dollar-neutral, original model + column 3's trading") or {}).get("sharpe"),
                "mse_dollar_retuned_trading": (_v25_all.get("3. Dollar-neutral, MSE-retuned") or {}).get("sharpe"),
                "gbdt/trading_of_column_6": (_v25_all.get("8. Beta-neutral, original model + column 6's trading") or {}).get("sharpe"),
                "mse_bn_retuned_trading": (_v25_all.get("6. Beta-neutral, MSE-retuned") or {}).get("sharpe")}.get(_k)
        _rows2.append([_book, _trade, _model, f"{_r24[0]:.2f}", f"{sum(_d[y]['sharpe'] for y in _yrs) / 6:.2f}", f"{sum(_d[y]['return_pct'] for y in _yrs) / 6:.1f}%", f"{_sh:.2f}", f"{_ca:.2f}", f"{_dd:.1f}%", f"{_s25:.2f}" if _s25 is not None else "not run"])
    _factorial = table(["Book", "Trading settings", "Model", "2024 Sharpe", "2018&ndash;23 mean Sharpe", "Mean return", "Continuous Sharpe", "Calmar", "Max drawdown", "2025 Sharpe"], _rows2, "num wide")

    APPENDIX_C = (
        "<h2>Appendix C. Tuning variants side by side</h2>"
        "<p>LightGBM was tuned three ways on 2024: the original round (a small search), a Sharpe-based retune (model and trading settings both chosen by the book's Sharpe), and an MSE-based retune (model chosen by validation squared error, trading settings by Sharpe). "
        "Each retune was run for both books, so there are six variants. All were tuned on 2024 only; 2018&ndash;2023 is the walk-forward check, in which each year's model is refitted on its window with the settings held fixed. "
        "Columns 1 and 4 were part of the pre-set 2025 comparison; the other four were run on 2025 afterwards, for information only (section 9). All six close out at each month end, trade once a day at 15:30 in the 300 most liquid stocks with a 2% cap, and pay 1 bp per trade.</p>"
        + _six
        + "<h3>Same trading settings, different model</h3>"
        "<p>M1 is the original model (columns 1 and 4) and M3 the MSE-chosen model (columns 3 and 6). Each is run on the same trading settings, both the original ones and the retuned ones.</p>"
        + _factorial
        + "<ul>"
        "<li><b>On the original trading settings the original model is better:</b> mean Sharpe 0.94 against 0.78 for the dollar-neutral book and 0.90 against 0.63 for the beta-neutral book.</li>"
        "<li><b>On column 3's settings the two are about level</b> (0.95 against 0.91), with the MSE model showing the lower drawdown (12.4% against 14.8%). <b>On column 6's settings the original model is better</b> (0.86 against 0.66).</li>"
        "<li><b>On 2018&ndash;2023 the retuned trading settings do not help the original model:</b> 0.94 to 0.95 for the dollar-neutral book, and 0.90 to 0.86 for the beta-neutral book with the maximum drawdown rising from 11.1% to 17.9%. "
        "They only lifted the MSE model, from 0.78 to 0.91 and from 0.63 to 0.66. <b>On 2025 the picture is mixed:</b> column 6's settings lifted the original model from 2.08 to 2.35, while column 3's lowered it from 1.69 to 1.43.</li>"
        "<li><b>Reading:</b> column 3's closeness to column 1 comes from its trading settings offsetting a weaker model. It is not a better candidate.</li>"
        "</ul>"
        "<h3>Why the original settings were kept</h3>"
        "<ul>"
        "<li><b>No measurable gain.</b> Column 3 matches column 1 on Sharpe (0.91 against 0.94) and return (5.8% against 6.1%). Its lower drawdown (12.4% against 16.7%) is one path over six years and could be luck. On 2025, run afterwards for information, it scored 1.40 against 1.69.</li>"
        "<li><b>It is not only the trading settings that differ.</b> The model differs too, and on equal trading settings the original model is at least as good. A wider search does not make the winner better: the 24 models differed in validation error by only 0.03%, so the MSE choice is close to arbitrary.</li>"
        "<li><b>Fewer tuned choices, less selection bias.</b> The retunes each took the best of 48 to 192 settings on one year, and they did not carry over to other years.</li>"
        "<li><b>The finalists were fixed before 2025.</b> Adding a candidate created afterwards would need a second look at 2025, which would weaken it as a selection year.</li>"
        "</ul>"
    )

    BETA_SECTION += (
        "<h3>Retuning LightGBM for each book</h3>"
        "<p>LightGBM was also retuned on 2024 separately for the dollar-neutral and the beta-neutral book, in two ways: choosing the model and trading settings by Sharpe, and choosing the model by validation squared error and the trading settings by Sharpe. "
        "The settings, results and a model-against-trading-settings comparison are in Appendix C.</p>"
        "<ul>"
        "<li><b>Both retunes looked better on 2024 and neither held up on 2018&ndash;2023.</b> The beta-neutral book's mean Sharpe was 0.38 and 0.66 for the retunes against 0.90 for the original.</li>"
        "<li><b>The original model matched or beat the retuned one on the same trading settings</b>, so the original settings stand.</li>"
        "</ul>"
    )

VARIANTS_2025_SECTION = ""
_v25_path = models / "variants_2025.json"
if _v25_path.exists() and SELECT_2025:
    _v25 = json.loads(_v25_path.read_text())
    _ref = json.loads((models / "comparison_2025.json").read_text())["rows"]
    _order = [("6. Beta-neutral, MSE-retuned", None), ("8. Beta-neutral, original model + column 6's trading", None), ("4. Beta-neutral, original", "gbdt/daily_half_quantile_bn"),
              ("1. Dollar-neutral, original", "gbdt/daily_half_quantile"), ("5. Beta-neutral, Sharpe-retuned", None), ("7. Dollar-neutral, original model + column 3's trading", None),
              ("3. Dollar-neutral, MSE-retuned", None), ("2. Dollar-neutral, Sharpe-retuned", None)]
    _rows_v = []
    for _label, _key in _order:
        if _key:
            _m = _ref[_key]; _beta = json.loads((models / "comparison_2025.json").read_text())["betas"][_key]
        else:
            _m = _v25[_label]; _beta = _m["beta"]
        _rows_v.append([_label, f'{_m["sharpe"]:.2f}', f'{_m["return_pct"]:.1f}%', f'{_m["max_drawdown_pct"]:.1f}%', f'{_m["calmar"]:.2f}', f'{_beta:.2f}'])
    VARIANTS_2025_SECTION = (
        "<h3>Variants run on 2025 afterwards, for information</h3>"
        "<p>After the pre-set comparison, the six remaining LightGBM variants from Appendix C (the retuned ones and the two cross combinations) were also run on 2025, with the same protocol: "
        "each model refitted on the eight years before 2025 (column 5 on 2010&ndash;2024) with settings fixed from the 2024 tuning. They were not part of the pre-set comparison, "
        "so <b>they do not change the selection</b>, and 2025 is no longer a fully clean selection year.</p>"
        + table(["2025, top/bottom book, $10M", "Sharpe", "Return", "Max drawdown", "Calmar", "Realised beta"], _rows_v, "num")
        + "<ul>"
        "<li><b>The beta-neutral books on column 6's trading settings scored highest on 2025</b> (2.50 with the MSE-chosen model, 2.35 with the original model), above the original beta-neutral book (2.08). "
        "On 2018&ndash;2023 the same settings were weaker than the original ones (mean Sharpe 0.86 against 0.90 with the original model), so 2025 and the earlier years disagree.</li>"
        "<li><b>The dollar-neutral retunes did worse than the original on 2025</b> (1.19, 1.40 and 1.43 against 1.69), as they did on 2018&ndash;2023.</li>"
        "<li><b>The rule would not change its pick:</b> had these been in the comparison, the top two (2.50 and 2.35) differ by 0.15, inside the 0.3 tie band, so the rule would still choose the plain LightGBM book.</li>"
        "<li><b>How much to read into it:</b> one year, with a one-year Sharpe standard error of roughly 1. A gap of 0.4 between 2.50 and 2.08 is not distinguishable from luck.</li>"
        "</ul>"
    )
    SELECT_2025 += VARIANTS_2025_SECTION

    # the 2025 row of Appendix C and a 2025 column in its model-against-trading table
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_appendix_d import build as _build_appendix_d  # noqa: E402
from report_appendix_e import build as _build_appendix_e  # noqa: E402

APPENDIX_D = _build_appendix_d(models, table)
APPENDIX_E = _build_appendix_e(Path(__file__).resolve().parents[1] / "models", table)

html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>S&amp;P 500 Long/Short Trading System: Results So Far</title>
<style>
@page {{ size: Letter; margin: 0.8in 0.75in; @bottom-center {{ content: counter(page) " / " counter(pages); font-size: 9pt; color: #777; }} }}
body {{ font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 10.3pt; line-height: 1.45; color: #1c1c1c; }}
h1 {{ font-size: 20pt; margin: 0 0 4pt 0; }}
.sub {{ color: #666; font-size: 10pt; margin-bottom: 14pt; }}
h2 {{ font-size: 13.5pt; margin: 18pt 0 6pt 0; padding-bottom: 3pt; border-bottom: 1px solid #ccc; page-break-after: avoid; }}
h3 {{ font-size: 11pt; margin: 12pt 0 4pt 0; page-break-after: avoid; }}
p {{ margin: 0 0 7pt 0; }} ul {{ margin: 0 0 8pt 0; padding-left: 18pt; }} li {{ margin-bottom: 3.5pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0; page-break-inside: avoid; font-size: 9.2pt; }}
th, td {{ border: 1px solid #c8c8c8; padding: 4pt 6pt; text-align: left; vertical-align: top; }}
th {{ background: #f0f0f0; font-weight: 600; }}
table.num td:not(:first-child), table.num th:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.wide {{ font-size: 8.4pt; }} table.wide td:first-child {{ white-space: nowrap; }} table.wide th, table.wide td {{ padding: 4pt 4pt; }}
.eq {{ font-family: Georgia, "Times New Roman", serif; font-size: 10.2pt; margin: 4pt 0 2pt 10pt; }} .eq .n {{ float: right; color: #555; font-family: Helvetica, Arial, sans-serif; font-size: 9pt; }} .eqnote {{ font-size: 8.8pt; color: #555; margin: 0 0 6pt 10pt; }}
table.split {{ page-break-inside: auto; }} table.split tr {{ page-break-inside: avoid; }}
table.feat {{ font-size: 8.6pt; page-break-inside: auto; }} table.feat tr {{ page-break-inside: avoid; }} table.feat td:nth-child(2) {{ text-align: center; width: 18pt; }} tr.grp td {{ background: #f0f0f0; font-weight: 600; }}
code {{ font-family: Menlo, Consolas, monospace; font-size: 8.8pt; background: #f3f3f3; padding: 0.5pt 3pt; border-radius: 2pt; }}
.note {{ background: #fff7e0; border-left: 3pt solid #e0a800; padding: 7pt 10pt; margin: 8pt 0 10pt 0; page-break-inside: avoid; }}
.figure {{ page-break-inside: avoid; margin: 8pt 0 10pt 0; }}
.caption {{ font-size: 9pt; color: #555; margin-top: 2pt; }}
.legend {{ font-size: 9pt; color: #52514e; margin-bottom: 2pt; }}
.key {{ margin-right: 14pt; white-space: nowrap; }}
.swatch {{ display: inline-block; width: 14pt; height: 2.5pt; vertical-align: middle; margin-right: 4pt; }}
</style></head><body>

<h1>S&amp;P 500 Long/Short Trading System</h1>
<div class="sub">Results &middot; 29 November 2026 &middot; 2026 was not used to build or choose anything (the packaged LightGBM models were run on it once afterwards; no numbers here); 2025 was used for the pre-set comparison, six variants for information and one check run (section 9, Appendix D)</div>

{SUMMARY_HTML}

<h2>2. Setup</h2>
<ul>
<li><b>Data:</b> one-minute bars for 419 tickers from January 2008 to late 2026, about 550 million regular-session bars before 2026. Prices are unadjusted, so splits are detected and handled in code.</li>
<li><b>Trading rules, as in the brief:</b> a target chosen with information through the close of bar <i>t</i> fills at the close of bar <i>t+1</i>; each fill costs 1 bp of traded notional; all positions are closed at the end of each month (configurable).</li>
<li><b>Capital and universe:</b> $10M, gross exposure capped at 1x capital, trading the 300 most liquid names by trailing dollar volume, at most 2% per name.</li>
<li><b>Data split:</b> train on 2010&ndash;2023, tune on 2024, select finalists on 2025, test once on 2026. 2026 is stored separately and the loader refuses to read it without an explicit flag.</li>
<li><b>Metrics, as defined in the brief:</b> Sharpe = mean daily P&amp;L / standard deviation of daily P&amp;L; Calmar = mean daily P&amp;L x 252 / largest peak-to-trough fall in cumulative P&amp;L. Annualized Sharpe is the daily figure times the square root of 252.</li>
</ul>

<h3>Forecast target</h3>
<p>For a decision made with information through the close of bar <i>t</i>, the trade fills at the close of bar <i>t+1</i>. The target is built from that fill price:</p>
<ul>
<li><b>1-day return:</b> the price at the same time of day on the next trading day (close of bar <i>t+1</i> again), divided by today's fill price, minus 1, adjusted for splits. The 5-day return is defined the same way, 5 trading days ahead. The tabular models were also fitted to a 30-minute and an end-of-day return, which are not used in the results.</li>
<li><b>Excess return:</b> that return minus its average across all eligible stocks in the same decision sample. This removes the market's move, so the models learn which stocks beat the others, not where the market goes.</li>
<li><b>Standardised:</b> the excess return divided by its cross-sectional standard deviation in the same sample, then clipped to the range &minus;4 to +4. This is what the models are trained on. Forecast quality is measured against the unscaled excess return.</li>
<li><b>Training rows:</b> ridge and LightGBM use 12 decision times a day (10:00 to 15:30 every 30 minutes); the neural models use 15:30 only. Rows from the last days of the year before the tuning or test year are dropped so that 5-day labels do not reach into it.</li>
</ul>
<h3>Loss functions</h3>
{table(["Model", "Loss and regularisation", "How training stops or is picked"], [
    ["Ridge", "Least squares plus an L2 penalty on the coefficients (strength per sample 0.001 or 0.1), solved in closed form; the intercept is not penalised.", "No iteration; the penalty was picked by 2024 rank correlation."],
    ["LightGBM", "Squared error, with L2 regularisation on leaf values (10), 31 leaves and at least 2,000 rows per leaf (500 in the daily-only fit).", "Early stopping on 2024 squared error, patience 30."],
    ["MLP, GRU, transformer (with or without attention across stocks)", "Squared error averaged over the known 1-day and 5-day targets, trained jointly with missing targets ignored. AdamW with weight decay 1e-4, one-cycle learning-rate schedule, gradient clipping at 1.0, 3 seeds averaged.", "Best epoch per seed picked by 2024 rank correlation, not by loss."],
])}
<p>All models use squared error, but the strategy uses only the ranking of the forecasts. A ranking loss or a loss on portfolio return after costs would match the objective more closely; neither was tried. Only the 1-day output of the neural models is used for trading.</p>

<h3>Single-task and multi-task training</h3>
{table(["", "Ridge and LightGBM", "Neural models"], [
    ["Setup", "Single-task: each model is fitted to one horizon's label alone.", "Multi-task: one network predicts the 1-day and 5-day labels together from shared layers, with a separate output for each."],
    ["Models fitted", "36: 4 horizons (30 min, end of day, 1 day, 5 days) x 3 training start years (2010, 2016, 2020) x 3 fits (ridge with two penalty strengths, and LightGBM).", "One network per variant (MLP, MLP with attention across stocks, GRU, transformer, transformer with attention), each with 3 seeds averaged."],
    ["Training rows", "All 12 decision times a day (a second, daily-only fit on 15:30 rows).", "15:30 rows only."],
    ["Loss", "Squared error on that one label.", "Squared error averaged over the known entries of both labels, with equal weight per entry and no task weighting."],
    ["Used for trading", "The 1-day model, chosen after comparing horizons on 2024.", "The 1-day output only. The 5-day output is an auxiliary task and is not used to trade."],
    ["Walk-forward", "The 1-day model refitted each year.", "The same network refitted each year for the epoch count found on 2024."],
], "split")}
<ul>
<li><b>Why the 30-minute and end-of-day labels are not in the multi-task networks:</b> at 15:30 the 30-minute label does not exist, because the market closes first, and the end-of-day label covers only the last 28 minutes. Those horizons also lost money in the tabular models.</li>
<li><b>Not compared:</b> I did not train a single-task (1-day only) network, so I do not know whether the 5-day task helped or hurt. I also did not train multi-task ridge or LightGBM models.</li>
<li><b>Reading the comparison:</b> the neural and tabular results differ in three things at once: model type, single-task against multi-task, and training rows (15:30 only against all 12 times). A difference between them in section 11 therefore cannot be attributed to the architecture alone.</li>
</ul>

<h2>3. How the trading design was chosen</h2>
<p>This section records the main design choices and how much evidence supports each. Most of the evidence is from 2024, the tuning year.</p>
{table(["Decision", "Choice", "Basis", "Evidence"], [
    ["Forecast horizon", "1 day (5 days also fitted)", "Ridge and LightGBM were fitted to 30-minute, end-of-day, 1-day and 5-day returns and backtested on 2024.", "Tested on 2024 only. Only the 1- and 5-day models paid after costs."],
    ["Rebalance frequency", "Once a day", "Rebalancing every 30 minutes and trading all or half of the gap lost money. Rebalancing every 30 minutes but trading only 10% of the gap did about as well as once a day.", "Partly tested. Nothing slower than daily was tried."],
    ["Decision time", "15:30 (decision bar 15:30&ndash;15:31, fill at the close of the next bar)", "Judgement. A late-day decision uses nearly all of the day's information, the fill happens before the close, and positions are held overnight anyway.", "Not tested. The 11 other sample times could be tried with ridge and LightGBM without refitting."],
    ["Fraction of the gap traded", "Half", "Cuts turnover and so costs. The position becomes 0.5 x today's target + 0.5 x yesterday's position, a weighted average of recent target books.", "Coarse test on 2024; the result was mixed (below)."],
    ["Training sample times", "12 a day (10:00 to 15:30, every 30 minutes) for ridge and LightGBM; 15:30 only for the neural models", "Tractable, and neighbouring samples have heavily overlapping labels.", "Not tested directly. LightGBM scored higher on 15:30 rows when trained on all 12 times (0.0282 against 0.0220), but the two fits also differed in start year and tree settings. For the transformers, see section 6."],
    ["Label", "1-day return, fill to the same time next day, less the cross-sectional mean, standardised", "Chosen by comparing horizons, not derived from the trading schedule. It matches the interval between consecutive daily fills.", "The position averages target books over about a day or two, so the label horizon does not exactly match the holding period. 2- and 3-day labels untested."],
    ["Portfolio", "Dollar-neutral; top and bottom 10% or rank-weighted; weights divided by 20-day volatility; 2% cap per stock; target gross exposure 1x capital", "Design from the brief's long/short, controlled-risk framing.", "Not beta-neutral. No cash or exposure rule: the book always aims for full exposure."],
    ["Month end", "Full close-out on the last trading day of each month", "Required by the brief.", "Applied in every result."],
], "split")}
<h3>Evidence on trading frequency</h3>
<ul>
<li><b>Rule baselines (section 5):</b> every intraday rule lost after costs, with turnover of 2 to 105 times capital a day. Only the daily-horizon 5-day reversal rule cleared the 1 bp cost.</li>
<li><b>Intraday-horizon models:</b> with the first features, every 30-minute and end-of-day ridge and LightGBM model lost money on 2024 (Sharpe &minus;2.5 to &minus;10.5) when rebalanced every 30 minutes with the full or half gap. With the richer features none ranked in the top 30 of 60 settings. Slower trading for these horizons was not tested.</li>
<li><b>1-day LightGBM on 2024, rank-weighted, annualized Sharpe:</b></li>
</ul>
{table(["Schedule", "First features", "Richer features"], [
    ["Daily, full gap", "1.02", "2.86"],
    ["Daily, half gap", "1.24", "2.68"],
    ["Every 30 minutes, 10% of the gap", "1.26", "2.64"],
    ["Every 30 minutes, full gap", "&minus;1.72", "not in the top 30"],
], "num")}
<ul>
<li><b>Walk-forward, 2018&ndash;2023, LightGBM rank-weighted, mean Sharpe:</b> daily at half the gap 0.87 (3.8% a year) and every 30 minutes at 10% of the gap 0.90 (4.4% a year), essentially equal.</li>
<li><b>Reading:</b> a 1-day forecast should not be traded fast, and how much is traded toward the target each time matters more than how often it is checked. Once a day was kept because it is simpler and cheaper to run, not because it clearly won.</li>
</ul>
<h3>What the daily schedule does</h3>
<ul>
<li>Each stock gets exactly one trade a day, at the close of the bar after 15:30. The remaining half of the gap carries into the next day, so the position approaches the target without reaching it.</li>
<li>On the last trading day of a month the position is closed fully instead.</li>
</ul>
<h3>Ideas listed early on, and what became of them</h3>
<ul>
<li><b>Market exposure:</b> the realised beta is measured in section 8 (about 0.1 to 0.2 of capital). Beta-neutral sizing was tried later (section 8, Appendix C). A confidence threshold (trade only when the predicted spread exceeds costs), exposure that scales with forecast strength or volatility, and a separate market-direction overlay remain untried.</li>
<li><b>Schedule:</b> decision times other than 15:30 were tested later and the results are flat from 10:00 to 15:30 (Appendix D). Rebalancing less often than daily remains untried.</li>
<li><b>Training:</b> neural models trained on all sample times, and ranking, tail and Huber losses, were tested later with no resolved gain (Appendix D). Training on the intraday horizons, denser sampling and pruning the 61 features using walk-forward results remain untried.</li>
</ul>

<h2>4. Checks on the simulator</h2>
<p>Four strategies with known answers were run through the simulator on the full universe for 2025 before any model was built.</p>
{table(["Strategy", "P&L on $10M", "Expected", "Result"], [
    ["Do nothing", "0", "Exactly zero everywhere", "Pass"],
    ["Equal-weight buy and hold", "+$1.55M", "Close to the market's return", "Pass (15.5%)"],
    ["Random long/short", "&minus;$3.16M", "About minus its costs ($3.27M)", "Pass"],
    ["Cheating oracle (looks ahead)", "+$78.2M", "Very large profit, no drawdown", "Pass"],
])}
<p>In addition, 33 automated tests cover fill timing, costs, overnight carry, splits, the month-end flatten, and a check that no strategy's positions change when future bars are altered. Training features were confirmed identical to the features the live strategy computes, on three sample dates including an early-close day. The magnitude and own-history features of the two selected MLPs were checked the same way on 10 dates (Appendix E).</p>

<h2>5. Rule baselines, 2010&ndash;2024</h2>
{base_table}
<ul>
<li><b>The hurdle is 1 bp per dollar traded.</b> Only the 5-day reversal rule clears it. Intraday reversal is real before costs but 5 to 30 times too small to trade.</li>
<li><b>This table predates two later data fixes</b> (section 12). The 5-day reversal's 2024 result moved from 3.1% to 3.2% after them, so the picture is unchanged.</li>
</ul>

<h2>6. Model results on 2024 (tuning year)</h2>
<p>All models forecast the next-day excess return and are traded identically: one rebalance a day at 15:30, half the gap to the new book traded each time, long the top 10% and short the bottom 10% of forecasts, positions held overnight. $10M capital, after 1 bp costs.</p>
{table_2024}
<div class="figure">{chart}
<div class="caption">Cumulative P&amp;L after costs during 2024, $10M capital.</div></div>
<div class="note">These figures flatter the models. LightGBM's tree count, each network's stopping epoch and the trading settings were all chosen on 2024. Section 7 is the fairer estimate.</div>
{ALL_TIMES}

<h2>7. Walk-forward check on 2018&ndash;2023</h2>
<p>For each year, the model was refitted on the eight years before it with fixed settings (no early stopping) and traded with the settings chosen on 2024. None of these years was used to tune anything.</p>
<h3>Annualized Sharpe after costs</h3>
{wf_table("sharpe", ".2f")}
<h3>Return on capital after costs</h3>
{wf_table("return_pct", ".1f", "%")}
<h3>Maximum drawdown, % of capital</h3>
{wf_table("max_drawdown_pct", ".1f", "%")}
{wf_note}
<ul>
<li><b>2021 was the weak year</b> for every approach, and 2020 had the largest drawdowns (March 2020).</li>
<li><b>The transformer trained on all 12 decision times</b> had the best Sharpe of any model in 2019 and 2020, the worst in 2022 (&minus;0.82), and a mean of 0.67: level with the other neural models and below LightGBM (0.94).</li>
<li><b>The gap to 2024 is large</b> (Sharpe about 0.9 here against about 2.2 on 2024). Part of it is tuning on 2024; part may be that 2024 was simply a good year, as 2023 was.</li>
</ul>

{BETA_SECTION}

{SELECT_2025}

{WINDOW_SECTION}

<h2>11. Forecast quality</h2>
<p>Rank correlation between the forecast and the realised next-day excess return, averaged over decision times in 2024. Values this small are normal for return forecasting.</p>
{ic_table}
<ul>
<li><b>Richer features roughly doubled forecast quality.</b> The additions are overnight and intraday return splits, market-beta and principal-component residual returns, 120- and 250-day momentum, illiquidity, skew and range measures.</li>
<li><b>Neural models score highest here</b>, but each network's stopping epoch was chosen on these same rows, so the comparison favours them.</li>
<li><b>Older data helps.</b> Models trained from 2010 or 2016 beat models trained only from 2020 at the 1-day horizon.</li>
</ul>

<h2>12. What I learned on the way</h2>
<ul>
<li><b>Intraday horizons did not pay at 1 bp in the settings tested.</b> The 30-minute and end-of-day ridge and LightGBM models lost money after costs on 2024 when rebalanced every 30 minutes, trading 50% or 100% of the gap. With the first features all of them lost (Sharpe &minus;2.5 to &minus;10.5); with the richer features none ranked in the top 30 of 60 settings. Slower trading for these horizons was not tested, and no neural model was trained on them.</li>
<li><b>Trading less is what makes it profitable.</b> With the first feature set, the same 1-day LightGBM forecast lost 6.6% when fully re-traded every 30 minutes and made 3.6&ndash;6.7% when traded once a day at half speed.</li>
<li><b>Split detection needs more than price.</b> A one-third overnight crash looks like a 3-for-2 split. The rules now use dollar volume and trading gaps as well, and accept 124 splits before 2026. The list was checked against memory of the events, not against a corporate-actions source.</li>
<li><b>Tickers are reused.</b> MRNA and COHR, among others, carry an earlier company's history. A price older than five sessions is now dropped so a returning ticker does not inherit the old company's price. This was found because one feature differed between training and live computation.</li>
<li><b>Live features must equal training features exactly, and the check found a real gap.</b> The own-history feature of 250-day momentum needs 311 sessions of history, so a short warm-up gave zeros on the first traded days; the live signal now declares a 320-session warm-up. Early-close days needed their own rule because the usual decision bar is not a training time (Appendix E).</li>
<li><b>Scratch data in the temporary folder is not safe.</b> A clean-up emptied several folders once. Everything was rebuilt from the original archives and saved copies, and the 2024 results reproduced the earlier report; the rule-baselines table (section 5) changed slightly when regenerated, probably because of later simulator fixes (unverified).</li>
<li><b>Early-close days carry stray prints after the bell.</b> The session is now cut at the last minute with normal activity, so the 39 half days before 2026 trade and close correctly.</li>
</ul>

<h2>13. Caveats</h2>
<ul>
<li><b>No dividends, borrow costs or short-sale limits</b> are modelled. Dividends are not in the data.</li>
<li><b>Survivorship:</b> the 419 tickers are not a point-in-time record of index membership.</li>
<li><b>Fills:</b> a minute with no trade keeps the last price, and a fill in that minute uses it. Restricting to the 300 most liquid names limits how often this happens, but it is not zero.</li>
<li><b>Capacity:</b> results are for $10M with no market impact beyond the 1 bp cost.</li>
<li><b>Single tuning year:</b> all tuning used 2024 only.</li>
<li><b>2025 is not a clean holdout:</b> it was used for the pre-set selection, for six variants run for information and for one check run (see section 9 and the summary).</li>
<li><b>Stock splits are unverified:</b> the 124 splits before 2026 and the 7 detected in 2026 were not checked against a corporate-actions source.</li>
</ul>

<h2>14. Next steps</h2>
<ul>
<li>Finalists chosen (ridge, LightGBM and the LightGBM + MLP blend, each dollar-neutral and beta-neutral): done.</li>
<li>2025 comparison: done (section 9). The pre-set rule selects plain LightGBM, which is the default of the packaged models; whether to carry the beta-neutral version instead is open (it runs from a spec with one extra key, Appendix E).</li>
<li><b>2026:</b> no model was built or chosen using it. The packaged LightGBM models were run on it once, with nothing changed afterwards (not reported here), and the neural models have not been run. Using 2026 to choose between models would spend it.</li>
<li>Transformer variants trained on all 12 decision times a day: done on 2024 for both (section 6) and walk-forward for the plain transformer (section 7); the MLP on all times is done too (Appendix D). Still to do: a walk-forward for the attention variant and an all-times GRU.</li>
<li><b>Does older data help?</b> Tests 1 (frozen models) and 2 (training windows and recency weighting) are done (section 10): pre-2020 data still helps for the 1-day forecast, and training only on 2020 onward scored lowest. Test 3, denser sampling from 2020 (every 10 minutes instead of every 30, about 3 times the rows), would separate data age from data amount, then train the neural models on it. It has not started and is lower priority given these results.</li>
<li><b>Why the networks trail LightGBM: done (Appendix D).</b> The suggested fixes were carried out (a fixed learning-rate schedule with a stopping epoch chosen on an inner validation year, more seeds, six alternative losses, magnitude, own-history, missing-value, peer, cluster and lead-lag features, all-times training, a residual MLP and a TCN). None gave a resolved gain. Not yet tried: a tuned TCN, tuned MLPs for the feature sets, the rank-correlation and tail-weighted squared-error losses (implemented, not run), the Huber loss on the MLP with a retune, and genuinely new raw inputs.</li>
<li><b>Optimizer comparison (optional, low priority).</b> AdamW against Muon and Shampoo/SOAP on the MLP and the transformer, with at least 5 seeds each, judged on 2024 validation only. These optimizers mainly speed up convergence on large models, whereas here the limit is signal-to-noise and overfitting after epoch 3 to 6, so I expect little or no gain. A difference smaller than the seed-to-seed spread (about 0.01 in rank correlation) would count as nothing. This is an expectation, not a tested result.</li>
<li><b>LightGBM retuned separately for each book: done (Appendix C).</b> Neither the Sharpe-based nor the MSE-based retune beat the original settings on 2018&ndash;2023. A later grid chosen by AUC (Appendix D) looked better on 2018&ndash;2023 but did not separate from the original on 2025.</li>
<li><b>Recency-weighted trading check (offered, not started).</b> Refit ridge and LightGBM each year over 2018&ndash;2023 with recent years weighted more, and compare trading results; about 10 minutes of CPU.</li>
<li>Optional tests listed in section 3: the time of day is done (flat from 10:00 to 15:30, Appendix D); the rebalance schedule and more training samples per day are not. Beta-neutral sizing was tried for ridge and LightGBM (section 8) and carried into the 2025 comparison.</li>
<li><b>Standalone repository: done (Appendix E).</b> Code, README, the packaged models and checks. Untested for a recipient: running the packaged models on 2026 data on their machine.</li>
</ul>
<h2>Appendix A. Features and how they are processed</h2>
<p>All models except the rule baselines use the same 61 tabular features. They are computed at each decision time <i>t</i> from bars up to <i>t</i> and completed earlier sessions only, with the same code in training and live trading (checked to give identical values). The first three groups update through the day; the rest depend only on completed sessions and are fixed for the whole day.</p>
{feature_table()}
<h3>Processing before the models see them</h3>
<ul>
<li><b>Eligible stocks at a decision time:</b> the 300 most liquid by 20-session median dollar volume, with a price of at least $5, a full set of recent closes, and a trade in the decision bar. If fewer than 20 qualify, no new target is set.</li>
<li><b>57 of the 61 features become cross-sectional ranks.</b> For each feature, the eligible stocks are ranked at that moment and the value is (rank + 0.5) / N &minus; 0.5, where N is the number of stocks with a valid value. The result is evenly spread over (&minus;0.5, +0.5), with the endpoints themselves never reached (for 300 stocks, &minus;0.498 to +0.498). The lowest raw value gets the lowest rank, and ties are broken arbitrarily.</li>
<li><b>Missing or infinite values</b> are set to 0, the middle of the rank range, and are left out of N.</li>
<li><b>No other transformation:</b> no z-scoring, clipping or winsorising of raw values. Ranking makes each feature robust to outliers and puts all of them on one scale. The cost is that magnitude is lost: a stock that moved 10% and one that moved 3% look alike if they are adjacent in the ranking.</li>
<li><b>The 4 market-wide features are not ranked.</b> They enter as raw numbers (returns as fractions, time of day as a fraction of the session), with missing values set to 0. Because they are identical for all stocks at a time, they can only help models condition their stock-level predictions.</li>
<li><b>Same inputs for all models:</b> ridge, LightGBM and the networks take these 61 values as they are. The rule baselines use none of them.</li>
</ul>
<h3>Extra input for the GRU and transformer</h3>
<p>Each stock also gets a 60-session history of 8 daily channels: overnight return, intraday return (open to close), first-30-minute return, last-30-minute return, high-low range, close location within the range, log of dollar volume relative to its 60-session median, and intraday volatility. The last step is today so far, with today's volume scaled up to a full session. Within each day, every channel is standardised across the liquid universe (mean 0, standard deviation 1), clipped to &minus;5 to +5, with missing values set to 0. Histories shorter than 60 sessions are padded with zeros.</p>
<h3>How the features were chosen, and which mattered</h3>
<ul>
<li><b>Chosen from general knowledge, not screened on returns.</b> The first 34 features came from the standard families in cross-sectional return forecasting (reversal, momentum, volatility, liquidity, price relative to VWAP and recent highs and lows, time of day). After the first results showed forecasts were weak and only the daily horizon paid, I added 27 daily-horizon features of the same kind. Those additions were written once and not revised after seeing results. No feature has been removed or tested one at a time.</li>
<li><b>Hindsight:</b> the decision to expand the daily features was influenced by the first round's 2024 results. No individual feature was kept or dropped because of its score, and 2025 and 2026 played no part.</li>
</ul>
<p>Importance of the strongest features for the 1-day forecast on 2024, at the 15:30 decision time (base rank correlation 0.028 for LightGBM and 0.026 for ridge). "IC drop" is how much the rank correlation falls when that feature is shuffled across stocks within each day.</p>
{table(["Feature", "LightGBM gain", "LightGBM IC drop", "Ridge IC drop", "Ridge sign"], [
    ["momentum_250d_skip_20d", "9.5%", "0.0079", "0.0143", "+"],
    ["ret_2d", "4.1%", "0.0066", "0.0005", "&minus;"],
    ["move_in_sigmas", "1.4%", "0.0050", "0.0012", "&minus;"],
    ["residual_today", "2.1%", "0.0035", "0.0114", "&minus;"],
    ["ret_since_prior_close", "1.5%", "0.0032", "0.0090", "&minus;"],
    ["overnight_5d", "2.5%", "0.0031", "0.0020", "&minus;"],
    ["momentum_120d", "4.3%", "0.0016", "0.0004", "+"],
], "num")}
<ul>
<li><b>Two groups carry the signal:</b> slow momentum (positive) and short-term reversal over 1 to 5 days (negative). None of the minute-level returns, VWAP deviation or volume-surprise features made the top 22 on either measure.</li>
<li><b>Caveats:</b> this is 2024 only, with one shuffle per feature, so differences of about 0.001 are within noise. Gain overstates some features. The 4 market-wide features cannot be measured this way, because they are identical across stocks within a day; they hold 13.6% of LightGBM's gain, and whether they help or only let the trees memorise individual days is untested.</li>
</ul>

{ARCH_SECTION}

{APPENDIX_C}

{APPENDIX_D}

{APPENDIX_E}
</body></html>"""
out.write_text(html)
print("wrote", out)
