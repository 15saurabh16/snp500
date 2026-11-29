# snp500

A long/short equities system for S&P 500 one-minute bars: data ingestion, an event-driven simulator, rule baselines, learnt
forecast models (ridge, LightGBM, neural networks), a walk-forward evaluation, and the analysis that led to the models in
`models/`. It is self-contained.

**Hand-over in one paragraph.** `models/` holds three trained LightGBM models plus strategy specs (`models/neural/` holds seven older neural networks and a blend, for reference, and `models/neural_refit/` two MLPs refitted for 2026). To run the system on new
data (for example 2026): install with `uv sync`, turn the raw per-ticker parquet files into per-day files with
`snp500 ingest`, then run `snp500 evaluate --strategy models/<name>.json --allow-holdout` for the dates you want. The models
were trained only on data up to 20 December 2025. **No 2026 data was read at any point while building or choosing them, and the loader
refuses 2026 unless you pass `--allow-holdout`.** After the LightGBM models were packaged their owner ran them over 2026 once and changed nothing afterwards (those results are not included here); the neural models have not been run on 2026.

A four-page summary is [`docs/SNP500_Summary.pdf`](docs/SNP500_Summary.pdf). The full results report, with every table and its limits, is [`docs/SNP500_Trading_System_Results.pdf`](docs/SNP500_Trading_System_Results.pdf) (55 pages; Appendix D covers the later experiments and Appendix E the hand-over package).

Contents: [Quick start](#quick-start) · [The task rules](#the-task-rules-implemented) · [Packaged models](#packaged-models) ·
[Running on your data](#running-on-your-data) · [Modifying things](#modifying-things) · [Retraining](#retraining-from-raw-data) ·
[How the code is organised](#how-the-code-is-organised) · [What was learnt](#what-was-learnt-and-how-far-to-trust-it) ·
[Pitfalls](#pitfalls) · [Notes for agents](#notes-for-agents)

## Quick start

```bash
uv sync                                   # Python >= 3.11; installs lightgbm, torch, polars, pyarrow, numpy
uv run pytest                             # no data needed; checks the simulator, models and the packaged files
uv run python scripts/verify_package.py   # no data needed; checks each packaged model against its manifest

# 1. raw per-ticker parquet files (one file per ticker, 1-minute bars) -> per-day files; 2026 goes to ingested/holdout/
uv run snp500 ingest --raw-dir /path/to/raw --out-dir /path/to/ingested

# 2. run the packaged models over a period (2026 needs --allow-holdout); results print as a table
uv run snp500 evaluate --data-dir /path/to/ingested \
    --start 2026-01-02 --end 2026-11-27 --allow-holdout \
    --strategy do_nothing buy_and_hold models/lgbm_mse_original.json models/lgbm_mse_tuned.json models/lgbm_huber_tuned.json \
    --json results_2026.json --daily-csv daily_pnl_2026.csv
```

`evaluate` reads about 257 sessions *before* `--start` (320 for the z + h MLPs, raised automatically) to build the features' history (`--warmup-days`), so the ingested data
must cover the preceding year as well. The raw files need the columns `symbol, date, start_ts, open, high, low, close, vwap,
volume, trade_count`; `ingest` keeps the regular session (09:30 to 16:00) only.

## The task rules (implemented)

- A decision made with information through the close of bar *t* fills at the close of bar *t+1*. The last decision of a day
  fills at the close of the next session's first bar.
- Each fill costs `--cost-bps` (default 1) of the traded notional.
- Every position is closed at the last bar of each period (`--flatten-every month` by default; `week` or an integer number of
  trading days also work).
- A minute without a trade keeps the last known price, and a fill in that minute uses it. A stock that stops trading is valued
  at its last price and sold there. A price older than 5 sessions is dropped, so a reused ticker cannot inherit an old company's price.
- Positions and prices are adjusted together on detected split dates (`ingest` detects them from price jumps, dollar volume and
  trading gaps; the list is in `ingested/splits.parquet`, with the evidence in `split_candidates.parquet`). Dividends are not modelled.

Metrics (`--json`, or the printed table): `pnl`; `return_on_capital` = P&L / `--capital` (default $10M); `return_on_exposure`
= P&L / average gross exposure; `sharpe_daily` = mean daily P&L / standard deviation of daily P&L (`sharpe_annualized` is that times
√252); `calmar` = mean daily P&L × 252 / the largest peak-to-trough fall of cumulative P&L; `turnover_per_day` (traded notional / capital).

## Packaged models

Three LightGBM models in `models/`, each a text model file (`.txt`) with a strategy spec (`.json`) that says how to trade it.
All three forecast the next day's cross-sectionally standardised excess return from the 61 features in
`snp500.features.FEATURES`, computed live from the bars. All three were trained on every decision time (12 a day) of
**2018-01-02 to 2025-12-19**, and all are traded the same way: once a day at 15:30, long the top 10% and short the bottom 10% of
forecasts, weighted by inverse 20-day volatility with a 2% cap per name, moving half the way to the new book each day, 300 most liquid
stocks (price at least $5), closed at each month end.

| Model | Objective and settings | What it is | Walk-forward 2018-2023 (net return, Sharpe) | One run on 2025 (net return, Sharpe) |
|---|---|---|---|---|
| `lgbm_mse_original` | squared error, 31 leaves, 2,000 rows per leaf, 15 trees | the candidate chosen by the rule fixed before looking at 2025 | 36.8%, 0.81 | 16.0%, 1.70 |
| `lgbm_mse_tuned` | squared error, 15 leaves, 8,000 rows per leaf, 300 trees | settings tuned on 2024 by AUC | 49.3%, 1.02 | 14.6%, 1.62 |
| `lgbm_huber_tuned` | Huber (threshold 1), 15 leaves, 8,000 rows per leaf, 150 trees | settings tuned on 2024 by AUC | 47.9%, 1.08 | 12.0%, 1.43 |

How to read the table. The walk-forward refits each model every year on the eight years before it (so those numbers are out of
sample, but the settings were chosen using 2024). The 2025 column is a single run of the same recipe; 2025 had also been used earlier for
a pre-set comparison, so it is not a clean selection year. **The differences between the three models are not statistically
resolved** (paired month-block bootstrap intervals for the Sharpe differences all include zero; see `artifacts/diagnostics/`).
`lgbm_mse_original` is the default because the pre-set rule picked it and it scored best on the 2025 run. `MANIFEST.json` lists every
setting, the training window, the feature list, a SHA-256 of each model file and the reference numbers.

### Neural networks (`models/neural/`)

Seven networks and one LightGBM + MLP blend, kept so the comparisons in the report can be reproduced and extended. **They are not the recommended models.** In the
walk-forward they scored below LightGBM (mean yearly Sharpe 2018-2023 of the refit-every-year recipe: MLP 0.68, GRU 0.64, transformer on all decision times 0.67, the
LightGBM + MLP blend 0.86, against 0.94 for LightGBM), and no network was ever a candidate. Also, **these weights are older than the LightGBM models**: they were
trained on 2010-2023 with each seed's stopping epoch chosen on 2024, so they have seen nothing after 2023 (the LightGBM models were fitted through 20 December 2025).
Each is three seeds averaged. The sequence models (GRU, transformers) read each stock's 60-day history, which `evaluate` builds from the bars.

| Spec (`models/neural/<name>.json`) | What it is | Trained on |
|---|---|---|
| `mlp` | two-layer MLP on the 61 features | 15:30 rows, 2010-2023 |
| `mlp_cross` | MLP plus one layer of attention across the stocks at the same moment | 15:30 rows, 2010-2023 |
| `gru` | GRU over the 60-day history, joined to the features | 15:30 rows, 2010-2023 |
| `transformer`, `transformer_cross` | transformer over the history, without and with attention across stocks | 15:30 rows, 2010-2023 |
| `transformer_all`, `transformer_cross_all` | the same two, trained on every decision time | all 12 times, 2010-2023 |
| `blend_lightgbm_mlp` | average of a LightGBM (2010-2023) and the MLP, each put on a common scale | a finalist in the 2025 comparison |

Run one exactly like the LightGBM models, for example `snp500 evaluate ... --strategy models/neural/mlp.json`. They need PyTorch (installed by `uv sync`).
`models/neural/MANIFEST.json` has the SHA-256 of each file; `scripts/verify_package.py` checks them, and `scripts/package_neural.py` rebuilds the folder from saved weights.
To refit a network on newer data, use `scripts/deep.py` (15:30 rows) or `scripts/deep_all_times.py`, then repackage.

### The two selected MLPs (`models/neural_refit/`)

`mlp_zh` and `mlp_alltimes_zh` were picked as the strongest MLP variants in the 2018-2023 comparisons. Each reads **175 inputs**: the 61 standard features, plus
**z**, how far each of the 57 ranked features is from the other stocks at that moment (a robust z-score, so magnitude survives the ranking), and **h**, each stock's
value against its own previous 60 sessions at the same decision time. Both use the same book as the other models.

| Spec | What it is | Reference, 2018-2023 refit-every-year recipe (net return, Sharpe) |
|---|---|---|
| `mlp_zh` | MLP on the 175 inputs, trained on the 15:30 rows | 40.4%, 0.80 (AUC 0.5183, weighted spread 9.0 bp/day) |
| `mlp_alltimes_zh` | the same, trained on every decision time (6 epochs) | 47.9%, 0.92 (AUC 0.5142, spread 9.0 bp/day) |

For comparison the plain MLP scored 24.4% and 0.49, and tuned LightGBM 49.3% and 1.02 on the same years. **None of these differences is statistically resolved**
(paired intervals include zero), more than a dozen MLP variants were compared on six years, and the gains did not survive combining with a residual network.
Treat the two as candidates, not as better than LightGBM.

- **Training:** 2018-2024 (rows up to 20 December 2024); 2025 only chose each seed's stopping epoch; 5 seeds averaged. So they have seen nothing after 2024, one year more than
  `models/neural/` but a year less than the LightGBM models. The all-times model's best stopping epoch was 1 or 2 for every seed.
- **Live features:** the specs carry `"features": "rank+z+h"`, which makes `evaluate` use `snp500.extras.ExtendedModelSignal`. It keeps each decision time's raw-feature history for the previous
  60 sessions, so it needs **320 sessions of warm-up** (`evaluate` raises `--warmup-days` to this automatically; the data must reach back that far). On early-close days, when
  the once-a-day decision bar is not one of the 12 training times, it uses the nearest training time at or before it.
- **Correctness check:** `scripts/check_live_features.py` runs the live code against the training table and requires an exact match. It matched on 10 dates of 2025, including the first trading
  day of the year and three early closes. Run it again after any change to `features.py` or `extras.py`.
- **Rebuild:** `scripts/refit_for_2026.py` (needs the datasets and extras for 2018-2025; see Retraining).

## Running on your data

1. **Install and test.** `uv sync && uv run pytest`.
2. **Ingest.** `snp500 ingest --raw-dir RAW --out-dir INGESTED`. Output: `INGESTED/bars/date=YYYY-MM-DD.parquet` for dates before 2026, and
   `INGESTED/holdout/bars/...` for 2026 onwards, with split tables beside each. Ingestion processes ticker files one at a time and takes a while.
3. **Evaluate** with `snp500 evaluate` (see the quick start). Useful options: `--capital`, `--cost-bps`, `--flatten-every`,
   `--by-year` (a per-year table), `--json`, `--daily-csv` (daily P&L per strategy), `--warmup-days`. Strategy names are either a spec `.json`
   or a built-in: `do_nothing`, `buy_and_hold`, `random`, `oracle` (cheats on purpose, a sanity check), and the rule baselines (`snp500 evaluate --help` lists them).
4. **Opening 2026.** Any `--end` on or after 2026-01-01 raises `PermissionError` unless `--allow-holdout` is given. That is deliberate:
   the models were built without touching 2026, so a run on it is a genuine out-of-sample test of them (the one earlier run of the LightGBM models is mentioned above). If you use it to choose between
   models, you have spent it.
5. **Sanity checks to run first.** `do_nothing` should earn exactly 0. `buy_and_hold` should resemble the market. `oracle` should earn
   an absurd amount. If you re-ingest raw data, compare `ingested/splits.parquet` against corporate-action records if you have them: the split list was
   checked from memory, not against a data vendor.

## Modifying things

A strategy spec is a small JSON file (`snp500/spec.py`):

```json
{"model": "lgbm_mse_original.txt",
 "trading":   {"rebalance_every": null, "flat_overnight": false, "trade_fraction": 0.5},
 "portfolio": {"mode": "quantile", "quantile": 0.1},
 "notes": {}}
```

`model` is a path relative to the spec: a `.txt` LightGBM file, a `.json` ridge file or a `.pt` network; a list averages several models
(each put on a common scale). `trading` is `TradingConfig` in `baselines.py`; `portfolio` is `PortfolioConfig` in `portfolio.py`:

| Field | Meaning (default) |
|---|---|
| `rebalance_every` | bars between rebalances; `null` = once a day, `bars_before_close` from the end (30, i.e. 15:30) |
| `trade_fraction` | share of the gap to the new book traded at each rebalance (1.0 in the config default; the packaged specs use 0.5) |
| `flat_overnight` | close everything at the end of every day (true in the default; the packaged specs use false) |
| `gross_leverage`, `universe_size` | 1.0 and 300 |
| `mode`, `quantile` | `quantile` = equal weight in the top and bottom share of stocks; `rank` = weight by centred rank |
| `inverse_vol`, `max_weight`, `min_names` | inverse 20-day volatility weights (true), 2% cap per name, no trade below 20 eligible names |
| `beta_neutral`, `beta_scale_limit` | scale the two sides so the book's beta is about zero; limit on the scaling (0.5) |

Common changes: **trade differently** by editing a copy of a spec. **Use another model** by pointing `model` at it (see retraining).
**Add a feature** by adding a column to `RANKED` or `COMMON` in `features.py` and computing it in `raw_features`; it changes
`FEATURES`, so every model must be retrained (model loading checks the feature list and refuses a mismatch). **Add a rule baseline**
in `baselines.py`. **Change costs or the flatten period** with the `evaluate` options. After any change, `uv run pytest` and rerun the sanity checks.

## Retraining from raw data

```bash
# features and labels, one file per year (about 4-5 GB for 2010-2025; takes tens of minutes)
uv run snp500 build-dataset --data-dir INGESTED --out-dir DATASET --start 2010-01-01 --end 2024-12-31
uv run snp500 build-dataset --data-dir INGESTED --out-dir DATASET_2025 --start 2025-01-01 --end 2025-12-31
# fit the three packaged models and rewrite models/
uv run python scripts/package_models.py --dataset DATASET --dataset-2025 DATASET_2025 --out models
```

`package_models.py` trains on 2018-01-01 to 2025-12-20 (eight years up to 20 December of the year before the year to be traded; the
last days are held out because the 5-day label would overlap the test year) and asserts that no 2026 date is used. To retrain for a later year, change
`TRAIN_FIRST` and `TRAIN_LAST` in that script, build the dataset for the new years, and re-run. A row of the dataset is one stock at one of 12 decision times
(bars 30, 60, ..., 360) with its features, the standardised and raw excess returns at four horizons, and a flag for the 15:30 row.

## How the code is organised

`src/snp500/`

| Module | What it does |
|---|---|
| `ingest.py`, `splits.py` | raw parquet to per-day files; split detection; 2026 quarantined |
| `data.py` | `BarStore`: dense (minute, symbol) day panels, forward-filled prices, the holdout guard |
| `sim.py`, `metrics.py` | the simulator (fills, costs, splits, flattening) and the metrics |
| `features.py`, `history.py` | the 61 features (and the 60-day histories for sequence models) from bars up to the decision time and earlier sessions only |
| `portfolio.py`, `baselines.py`, `strategies.py` | turn scores into a book; trading config; rule baselines and sanity strategies |
| `models.py`, `deep.py`, `spec.py` | ridge, LightGBM, blends; neural networks (MLP, residual MLP, GRU, TCN, transformer; several losses); strategy specs |
| `extras.py` | the magnitude (z) and own-history (h) feature blocks and the live signal that builds them (shared with the training build) |
| `dataset.py`, `cli.py`, `runtime.py` | training tables; the `snp500` command; a fix for the LightGBM/PyTorch OpenMP clash |

`scripts/` are research and reporting scripts that call the package; run them with `uv run python scripts/<name>.py --help`:
`package_models.py` (the packaged models); `walk_forward*.py`, `tune*.py` (earlier tuning and walk-forwards); `forecasts.py`, `loss_tests.py`,
`mlp_variants.py`, `feature_tests_lgb.py`, `tune_tail.py`, `tune_mlp.py` (Plan 2: losses, features, architectures); `build_extras.py`,
`build_peers.py`, `build_leadlag.py` (extra feature blocks); `refit_for_2026.py`, `check_live_features.py` (the two selected MLPs and the check of their live features); `decision_time.py`, `oracle.py`, `check_2025.py` (time of day, ceiling, the single 2025 run);
`diagnostics.py` (forecast and tail diagnostics with paired month-block bootstrap intervals); `report.py`, `report_appendix_d.py`, `report_appendix_e.py`
(build the long results report) and `short_report.py` (builds the four-page summary from `artifacts/`). `artifacts/` holds saved results (JSON, CSV, logs); `tests/` the tests.

## What was learnt, and how far to trust it

- **Data discipline.** Train 2010 to 2023, tune on 2024, select among finalists on 2025, 2026 untouched. 2025 was used for a pre-set comparison and,
  afterwards and for information only, for a few more checks, so it is not a clean selection year. Anything tuned on 2024 looks better on 2024 than it should.
- **Signal is small.** The daily rank correlation between forecast and next-day return is about 0.02, so the top 10% beats the bottom 10% about 52% of the time.
  A book of 30 stocks a side, traded daily at 1 bp a trade, turns that into roughly 5 to 6 bp of gross edge per dollar traded and a Sharpe near 1 over 2018 to 2023.
  A model that knew next-day returns exactly would earn hundreds of percent a year on the same book, which is the ceiling, not a target.
- **What gave no resolved gain** (all tested with paired intervals on 2018-2023): neural networks over LightGBM; tail-focused and ranking losses; magnitude, own-history, missing-value,
  peer, cluster and lead-lag feature blocks; training on all 12 times for the networks; a residual network or TCN; the time of day (flat from 10:00 to 15:30). Retuning
  on 2024 raised the 2018-2023 results somewhat, but not by a resolved margin and not on the 2025 run. The Huber objective improved rank quality on 2018-2023 but not on a single run on 2025.
- **Caveats.** No dividends, borrow costs or short-sale limits; the 419 tickers are not a point-in-time index membership; fills in a minute with no trade use the last price;
  results are for $10M with no market impact beyond the 1 bp cost; one tuning year. The full write-up, with every table and its limits, is Appendix D and sections 1 to 14 of the
  results report in `docs/` (`scripts/report.py` rebuilds it, but it needs the scratch data under `/tmp/snp500_data`, which is not in this repository).

## Pitfalls

- **Scratch data in `/tmp` is not safe.** A bulk cleanup once emptied several directories. Keep ingested data and datasets somewhere durable.
- **LightGBM and PyTorch in one process** clash over OpenMP on macOS. Scripts call `ensure_single_openmp()`, which re-executes the process with an
  adjusted library path; this means a script piped in on stdin (`python - <<EOF`) loses its input. Put code in a file.
- **Use `uv run`**, not the system Python, so the pinned environment is used.
- **numpy `RuntimeWarning`s** (all-NaN slice, `nanvar`, and similar) print during `evaluate` and dataset builds. They are expected: stocks with missing prices give NaN features, which the code handles. Filter them with `2>&1 | grep -v -i warn` if you like.
- **Shell word-splitting.** In zsh, `$LIST` is not split into words; use `${=LIST}` or write the arguments out.
- **PDF rendering** of the report needs WeasyPrint's native libraries; on macOS set `DYLD_FALLBACK_LIBRARY_PATH=/opt/homebrew/lib`.
- **Row alignment.** The extra feature blocks, the datasets and the saved forecasts are all row-aligned by (date, bar, symbol); the scripts assert this when they load.

## Notes for agents

- Read this file, then `snp500/features.py` and `snp500/baselines.py` before changing behaviour. Run `uv run pytest` after every change.
- **Never read or evaluate 2026 unless the user has said so explicitly.** The loader enforces this; do not work around it, and do not pass `--allow-holdout` on your own initiative.
- Do not use 2025 to select between models any more; treat any result there as a check only.
- Report results on 2018-2023 (2024 is the tuning year) with paired intervals: `scripts/diagnostics.py --last-year 2023` writes them. Say when a difference is within noise.
- Keep large binaries (`.npz` arrays, datasets) out of git. The packaged models in `models/` are tracked (LightGBM text files, and about 14 MB of neural weights in `models/neural/`); other `.pt` files under `artifacts/` are ignored.
- To verify a change did not alter results, re-run an earlier configuration and compare scores exactly (the runners are deterministic given the seeds).
