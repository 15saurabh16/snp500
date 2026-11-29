"""Build the short (about 4 page) summary report from the saved results in artifacts/.

    uv run python scripts/short_report.py docs/SNP500_Summary.html
    DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib uv run --with weasyprint python -m weasyprint docs/SNP500_Summary.html docs/SNP500_Summary.pdf

Numbers come from artifacts/diagnostics and artifacts/v2; the long report (docs/SNP500_Trading_System_Results.pdf) has every table and limit.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIAG, V2 = ROOT / "artifacts" / "diagnostics", ROOT / "artifacts" / "v2"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def table(header: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<table class="{cls}"><tr>{head}</tr>{body}</table>'


def build() -> str:
    inc = load(DIAG / "diag_sharpe_vs_incumbent_to2023.json")["pooled"]
    mlp = load(DIAG / "diag_mlp_combos_to2023.json")["pooled"]
    c25 = load(DIAG / "diag_check2025_vs_incumbent.json")["pooled"]
    cmp25 = load(V2 / "comparison_2025.json")["rows"]

    def row23(label: str, p: dict, note: str) -> list[str]:
        t = p["trading"]
        return [label, note, f"{t['net_return_pct']:.1f}%", f"{t['sharpe']:.2f}", f"{t['max_drawdown_pct']:.1f}%", f"{p['auc']:.4f}", f"{p['ic']:.4f}"]

    results_2018_23 = table(
        ["Model", "Settings, how chosen", "Net return", "Sharpe", "Max drawdown", "AUC", "Rank corr."],
        [
            row23("LightGBM, original", inc["lgb_mse_t15"], "squared error, 31 leaves, 15 trees; small search on 2024"),
            row23("LightGBM, tuned", inc["lgb_tuned_mse"], "squared error, 15 leaves, 8,000 rows/leaf, 300 trees; grid on 2024 by AUC"),
            row23("LightGBM, Huber", inc["lgb_tuned_huber1"], "Huber (threshold 1), 15 leaves, 8,000 rows/leaf, 150 trees; grid on 2024 by AUC"),
            row23("MLP, plain", mlp["mlp_mse"], "two layers of 128; ranks only, 15:30 rows"),
            row23("MLP, z + h features", mlp["mlp_f_zh"], "plain MLP plus magnitude and own-history features"),
            row23("MLP, all times + z + h", mlp["mlp_c_alltimes_zh"], "the same trained on all 12 decision times"),
        ], "num")

    def finalist(key: str, label: str) -> list[str]:
        r = cmp25[key]
        return [label, f"{r['sharpe']:.2f}", f"{r['return_pct']:.1f}%", f"{r['max_drawdown_pct']:.1f}%", f"{r['calmar']:.2f}"]

    finalists = table(["Finalist (selection year 2025)", "Sharpe", "Return", "Max drawdown", "Calmar"], [
        finalist("gbdt/daily_half_quantile", "<b>LightGBM, dollar-neutral (selected by the rule)</b>"),
        finalist("gbdt/daily_half_quantile_bn", "LightGBM, beta-neutral"),
        finalist("gbdt+mlp/daily_half_quantile", "LightGBM + MLP blend, dollar-neutral"),
        finalist("gbdt+mlp/daily_half_quantile_bn", "LightGBM + MLP blend, beta-neutral"),
        finalist("ridge/daily_half_quantile", "Ridge, dollar-neutral"),
        finalist("ridge/daily_half_quantile_bn", "Ridge, beta-neutral"),
        finalist("buy_and_hold", "Buy and hold (reference)"),
    ], "num")

    def row25(label: str, key: str) -> list[str]:
        t = c25[key]["trading"]
        return [label, f"{t['net_return_pct']:.1f}%", f"{t['sharpe']:.2f}", f"{t['max_drawdown_pct']:.1f}%", f"{c25[key]['auc']:.4f}"]

    check = table(["Packaged LightGBM model, one run on 2025", "Net return", "Sharpe", "Max drawdown", "AUC"], [
        row25("Original (squared error, 15 trees)", "check25_incumbent"),
        row25("Tuned squared error", "check25_tuned_mse"),
        row25("Tuned Huber", "check25_tuned_huber1"),
    ], "num")

    features = table(["Family (count)", "Examples"], [
        ["Returns so far today (11)", "returns over the last 1 to 120 minutes, since the open, since the prior close, gap, deviation from the day's VWAP, position in today's range"],
        ["Today's activity (5)", "intraday volatility, volume surprise against the stock's usual volume, share of volume in the last 30 minutes, average trade size"],
        ["Today against recent history (6)", "distance from the 20-day high and low, move in units of daily volatility, price level, first-30-minute return, return net of market beta"],
        ["Past returns, volatility, liquidity (10)", "1 to 60 day returns, 20 and 60 day volatility, 20-day median dollar volume and its trend"],
        ["Overnight versus intraday (6)", "sums of overnight and of open-to-close returns over 1, 5 and 20 sessions"],
        ["Shape of recent sessions (6) and distribution (4)", "last and first 30-minute returns, close location, range, skewness, extremes, illiquidity"],
        ["Market-adjusted (5) and factor residuals, momentum (4)", "60-day beta, idiosyncratic volatility, market-neutral residual returns, residuals after five principal components, 120 and 250 day momentum"],
        ["Market-wide, unranked (4)", "time of day, average 30-minute return, average return since the prior close, cross-sectional dispersion"],
    ], "feat")

    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>S&amp;P 500 long/short trading system: summary</title>
<style>
@page {{ size: Letter; margin: 0.55in 0.6in; @bottom-center {{ content: counter(page) " / " counter(pages); font-size: 8pt; color: #777; }} }}
body {{ font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 9.6pt; line-height: 1.4; color: #1c1c1c; }}
h1 {{ font-size: 17pt; margin: 0 0 2pt 0; }} .sub {{ color: #666; font-size: 8.6pt; margin-bottom: 7pt; }}
h2 {{ font-size: 11.6pt; margin: 9pt 0 3pt 0; padding-bottom: 1.5pt; border-bottom: 1px solid #ccc; page-break-after: avoid; }}
p {{ margin: 0 0 4.5pt 0; }} ul {{ margin: 0 0 5pt 0; padding-left: 14pt; }} li {{ margin-bottom: 1.8pt; }}
table {{ border-collapse: collapse; width: 100%; margin: 3pt 0 6pt 0; font-size: 8.6pt; page-break-inside: avoid; }}
th, td {{ border: 1px solid #c8c8c8; padding: 2.2pt 4pt; text-align: left; vertical-align: top; }}
th {{ background: #f0f0f0; font-weight: 600; }}
table.num td:not(:first-child):not(:nth-child(2)), table.num th:not(:first-child):not(:nth-child(2)) {{ text-align: right; font-variant-numeric: tabular-nums; }}
.note {{ background: #fff7e0; border-left: 3pt solid #e0a800; padding: 4pt 7pt; margin: 4pt 0 6pt 0; page-break-inside: avoid; }}
code {{ font-family: Menlo, Consolas, monospace; font-size: 7.8pt; background: #f3f3f3; padding: 0 2pt; border-radius: 2pt; }}
</style></head><body>
<h1>S&amp;P 500 long/short minute-bar trading system</h1>
<div class="sub">Summary of the build, the tuning and the results &middot; the long report (docs/SNP500_Trading_System_Results.pdf) has every table and its limits</div>

<h2>1. What was built</h2>
<p>A long/short equities system on one-minute bars for 419 S&amp;P 500 stocks (2008 to 2026). Once a day, at 15:30, a model scores the 300 most liquid stocks (price at least $5) by its forecast of the next day's excess return.
The book goes long the top 10% and short the bottom 10%, weighted by inverse 20-day volatility with a 2% cap per name, and moves half the way to the new target each day.
The simulator fills a decision at the close of the next bar, charges 1 bp per trade, closes everything at each month end, adjusts positions and prices for stock splits, and starts from $10M.
Metrics: P&amp;L, return on capital and on exposure, Sharpe (mean daily P&amp;L / its standard deviation, annualised), Calmar and maximum drawdown. Sanity strategies (do nothing, random, buy and hold, a cheating oracle) behave as they should.</p>
<p>The signal is small. The daily rank correlation between forecast and next-day return is about 0.02, so the top 10% beats the bottom 10% about 52% of the time. Costs decide whether that is tradable: the 30-minute and end-of-day forecasts, rebalanced every 30 minutes, lost money after costs in the settings tried, and a 1-day forecast traded once a day at half speed was the setup that paid.</p>

<h2>2. Data discipline</h2>
<ul>
<li><b>Training 2010&ndash;2023, tuning on 2024, selecting finalists on 2025.</b> 2026 was kept out of everything while the system was built.</li>
<li><b>Walk-forward on 2018&ndash;2023</b> is the main evidence: each year's model is refitted on the eight years before it (rows up to 20 December), with settings fixed from the 2024 tuning. These years were not tuned on, but the settings were chosen on a later year, which is a mild forward-looking bias. The 2024 numbers themselves are optimistic.</li>
<li><b>2025 was used more than once, and is not a clean single-use holdout.</b> First, a pre-set comparison of six finalists chose the strategy (section 5). Afterwards six more LightGBM variants were run on it for information only. Last, the three packaged LightGBM models were run on it once as a check, with the models and settings fixed beforehand and nothing chosen from the result.</li>
<li><b>2026:</b> no model was built, tuned or selected using it. After the models were packaged, the owner ran the three packaged LightGBM models over it once and changed nothing afterwards; those numbers are not part of this report. The packaged neural models have not been run on it.</li>
</ul>

<h2>3. Features and processing</h2>
<p>61 features per stock at each decision time, computed only from bars up to that time and from earlier sessions (training and live code are the same and were checked to give identical values).</p>
{features}
<ul>
<li><b>Ranking:</b> 57 of the 61 features are replaced by their cross-sectional rank at that moment, (rank + 0.5)/N &minus; 0.5, so each is spread evenly over (&minus;0.5, 0.5) and robust to outliers. Missing values become 0 (the middle). The 4 market-wide features enter as raw numbers.</li>
<li><b>Label:</b> the next day's return from the fill, minus the cross-sectional mean, divided by the cross-sectional standard deviation, clipped at &plusmn;4. Models train on 12 decision times a day (bars 30, 60, &hellip;, 360); trading uses 15:30.</li>
<li><b>Later feature blocks (used by two MLPs):</b> a robust cross-sectional z-score of each raw feature (magnitude that ranks drop), and each stock's value against its own previous 60 sessions at the same decision time, both clipped at &plusmn;3.</li>
</ul>

<h2>4. Candidate models, tuning and the choice of trading strategy</h2>
<ul>
<li><b>Models:</b> ridge regression, LightGBM, and neural networks (MLP, GRU, transformers, with and without attention across stocks), all forecasting the 1-day label (the networks also fit a 5-day one), mostly with squared error.</li>
<li><b>Tuning on 2024:</b> the book design (once a day, top and bottom 10%, half the gap, inverse-volatility weights) and the first LightGBM settings were chosen from small grids on 2024. Two later retunes (by Sharpe, and by validation squared error) did not carry over to 2018&ndash;2023, so the original settings stood. The tuned LightGBM models come from a grid on 2024 chosen by AUC (top 10% against bottom 10% of forecasts), not by trading results: leaves 15, 31, 63; rows per leaf 2,000 or 8,000; 150, 300 or 600 trees; Huber thresholds 0.5, 1, 2. The MLP variants were fitted with a held-out year to pick each seed's stopping epoch.</li>
<li><b>Strategy selection (pre-set rule):</b> six finalists were fixed first (ridge, LightGBM, and a LightGBM + MLP blend, each dollar-neutral and beta-neutral). The rule: highest annualised Sharpe on 2025, with a 0.3 tie band that defaults to plain LightGBM. The top two (beta-neutral LightGBM 2.08 and beta-neutral ridge 1.79) were within 0.3, so the rule chose <b>plain dollar-neutral LightGBM</b>. Beta-neutral LightGBM is the close alternative.</li>
</ul>

<h2>5. Results</h2>
<p style="page-break-after: avoid"><b>Walk-forward 2018&ndash;2023</b> ($10M, after 1 bp; return and Sharpe are over the six years as one series; AUC is the chance that a top-forecast stock beats a bottom-forecast stock, 0.5 being chance).</p>
{results_2018_23}
<p>Tuned and Huber LightGBM lead (Sharpe about 1.0 to 1.1), the original LightGBM and the better MLP variants follow (0.8 to 0.9), and the plain MLP trails (0.49), but <b>no difference between any two models is statistically resolved</b> (month-block bootstrap intervals for the paired Sharpe differences all include zero), and more than a dozen variants were compared on six years. In the original walk-forward (mean of yearly Sharpe ratios) LightGBM scored 0.94, a LightGBM + MLP blend 0.86, MLP 0.68, GRU 0.64 and ridge 0.65.</p>
<p style="page-break-after: avoid"><b>2025.</b> The pre-set comparison of the six finalists (rule above):</p>
{finalists}
<p style="page-break-after: avoid">And the one run of the three packaged LightGBM models on 2025, a check that the 2018&ndash;2023 performance carries through:</p>
{check}
<p>All three models were profitable on 2025, with Sharpe between 1.4 and 1.7, in line with 2018&ndash;2023, but the tuned and Huber settings did <b>not</b> beat the original on this year (and 2025 cannot separate them: a one-year Sharpe has a standard error of about 1). The two selected MLP variants have not been run on 2025.</p>

<h2>6. Other explorations, in brief</h2>
<ul>
<li><b>Loss functions:</b> squared error, Huber, pairwise tail-ranking losses (unweighted, weighted by return gap and by inverse volatility), tail classification and five-bucket quantile classification on the MLP, and binary and LambdaRank objectives on LightGBM. None gave a resolved gain on the MLP. Huber on LightGBM raised rank quality on 2018&ndash;2023 (AUC +0.007) with dollar results level, and did not repeat on 2025.</li>
<li><b>Architectures:</b> residual MLP, GRU, temporal convolutional network, transformers, attention across stocks, and training on all 12 decision times. The networks match ridge and trail LightGBM in the walk-forward; the variants give modest, unresolved gains that do not combine.</li>
<li><b>Feature additions:</b> cross-sectional magnitude alone does nothing; with own-history features it helps the MLP somewhat (AUC +0.004, in every year) and LightGBM not at all; missing-value flags do not help.</li>
<li><b>Inter-stock relations:</b> beta and principal-component residuals are among the 61 features. Same-day correlation peers, correlation clusters and lagged-correlation leaders added nothing for the MLP or LightGBM; the chosen leaders barely persist out of sample (0.001), so no graph model was built.</li>
<li><b>Market exposure:</b> the books carry a small positive beta (0.14 for LightGBM). Neutralising it cut drawdowns and raised Calmar on 2018&ndash;2023 without a consistent gain in return, and scored higher on 2025 without clearing the selection rule.</li>
<li><b>Other:</b> pre-2020 data still helps the 1-day forecast; the time of day (10:00 to 15:30) makes little difference (Sharpe 0.84 to 1.07); a model that knew next-day returns would earn roughly 500&ndash;850% a year on the same book, which is the ceiling, not a target.</li>
</ul>

<h2>7. Caveats</h2>
<div class="note">No dividends, borrow costs or short-sale limits are modelled; the 419 tickers are not a point-in-time index membership; a minute without a trade keeps the last price; results are for $10M with no market impact beyond the 1 bp cost; the split list (detected from price jumps, dollar volume and trading gaps) was checked from memory, not against a corporate-actions source. All tuning used one year (2024). Differences between the packaged models are within noise, so the choice among them rests on the pre-set rule, not on a demonstrated edge.</div>
</body></html>"""


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.write_text(build())
    print("wrote", out)
