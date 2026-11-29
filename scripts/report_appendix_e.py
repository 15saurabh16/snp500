"""Appendix E of the results report: the hand-over package. Numbers are read from the manifests in models/."""

from __future__ import annotations

import json
from pathlib import Path


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def build(models: Path, table) -> str:
    lgbm, neural, refit = _load(models / "MANIFEST.json"), _load(models / "neural" / "MANIFEST.json"), _load(models / "neural_refit" / "MANIFEST.json")
    if not (lgbm and neural and refit):
        return ""
    rows = []
    for name, m in lgbm["models"].items():
        w, s = m["reference_results"]["walk_forward_2018_2023"], m["reference_results"]["single_run_2025"]
        rows.append([f"<code>{name}</code>", f"{m['objective']}, {m['num_leaves']} leaves, {m['min_data_in_leaf']:,} rows/leaf, {m['trees']} trees",
                     f"{w['net_return_pct']:.1f}%, {w['sharpe']:.2f}", f"{s['net_return_pct']:.1f}%, {s['sharpe']:.2f}"])
    lgbm_table = table(["LightGBM model", "Settings", "2018&ndash;2023 walk-forward (return, Sharpe)", "One run on 2025 (return, Sharpe)"], rows, "num wide")
    t = lgbm["training"]
    rows = []
    for name, m in refit["models"].items():
        r = m["recipe_reference_2018_2023"]
        rows.append([f"<code>{name}</code>", f"{m['inputs']} inputs; {m['training_rows']:,} training rows; stopping epochs {m['best_epochs']}",
                     f"{r['net_return_pct']:.1f}%, {r['sharpe']:.2f} (AUC {r['auc']:.4f})"])
    refit_table = table(["Selected MLP", "Training", "Recipe reference, 2018&ndash;2023 (return, Sharpe)"], rows, "num wide")
    return (
        "<h2>Appendix E. Hand-over package</h2>"
        "<p>The code, the trained models and the checks are in a standalone repository (<code>snp500</code>), with a README written so that a person or an agent can install it, ingest raw data, run the system on any period, "
        "change the book, retrain, and find their way around. This appendix says what is packaged and how far it was verified.</p>"
        "<h3>What is packaged</h3>"
        + lgbm_table
        + f"<p>All three are trained on every decision time from {t['first_date']} to {t['last_date']} ({t['rows']:,} rows), the walk-forward recipe moved to the 2026 test year, and traded with the book of section 1 "
        "(top and bottom 10%, inverse volatility, half the gap, once a day). <code>lgbm_mse_original</code> is the candidate chosen by the pre-set rule and the README default. The reference numbers are from earlier out-of-sample runs of the same recipe, "
        "not predictions, and the differences between the three are not statistically resolved. The beta-neutral variant is not packaged as a separate file: adding <code>\"beta_neutral\": true</code> to the <code>portfolio</code> block of a copy of a spec runs it (tested).</p>"
        "<p><b>Networks.</b> <code>models/neural/</code> keeps the seven networks of the earlier comparison (MLP, MLP with attention across stocks, GRU, transformer and its attention variant, and two transformers trained on all decision times) and the LightGBM + MLP blend, "
        "trained on 2010&ndash;2023 with each seed's stopping epoch chosen on 2024. They are older than the LightGBM models and are not recommended; they are kept so the comparisons can be reproduced. "
        "<code>models/neural_refit/</code> holds the two MLPs selected from the 2018&ndash;2023 comparisons, refitted for 2026 on 2018&ndash;2024 with 2025 used only to choose each seed's stopping epoch (5 seeds):</p>"
        + refit_table
        + "<p>Their reference results are for the refit-every-year recipe, against 24.4% and 0.49 for the plain MLP and 49.3% and 1.02 for tuned LightGBM. None of these differences is resolved, more than a dozen MLP variants were compared on six years, and neither MLP has been run on 2025 or 2026.</p>"
        "<h3>Live features for the two selected MLPs</h3>"
        "<ul>"
        "<li>These MLPs read the 61 standard features plus the magnitude (z) and own-history (h) blocks. The own-history block compares a stock with its own previous 60 sessions at the same decision time, so the live code has to keep that history. "
        "The z and h functions were moved into the package and are used unchanged by both the training build and the live signal; rebuilding a stretch of the training table with the moved code reproduced the stored values exactly.</li>"
        "<li><b>Check against the training table:</b> the live features equal the stored rows exactly on 10 dates of 2025, including the first trading day of the year and three early-close days. The check first failed in an instructive way: the h block of the 250-day momentum feature needs 251 + 60 sessions of history, "
        "so with a short warm-up the first traded days saw zeros or short samples. The live signal now declares a 320-session warm-up and <code>evaluate</code> loads it automatically.</li>"
        "<li><b>Early-close days:</b> the once-a-day decision bar (30 bars before the close) is not one of the 12 training times, so the training table has no 15:30-type row on those days. The live signal uses the nearest training time at or before it, which matches rows the table does have.</li>"
        "</ul>"
        "<h3>Verification and limits</h3>"
        "<ul>"
        "<li>Every packaged file has a SHA-256 in its manifest; <code>scripts/verify_package.py</code> checks the hashes, the feature list, scores on random inputs and that each spec loads into the documented book, with no market data. "
        "For LightGBM, scores computed live from raw bars equalled scores from the training table exactly (295 stocks, three models, one day). From a clean export of the repository, the 33 tests, the verifier and a short <code>evaluate</code> run pass.</li>"
        "<li><b>2026:</b> the loader refuses 2026 unless <code>--allow-holdout</code> is given. No model was built, tuned or chosen using it. The owner ran the three packaged LightGBM models over it once afterwards and changed nothing; those results are not reported here, and the neural models have not been run on it. "
        "Ingestion detects 7 stock splits in 2026 (AMCR, APH, BKNG, CRWD, CVNA, KLAC, MNST); like the earlier list, they were not checked against a corporate-actions source.</li>"
        "<li><b>Data loss and regeneration:</b> a bulk clean-up of the scratch folder once emptied the 2026 files, the early datasets and some result files. They were rebuilt from the original archives (the pre-2026 data matched the originals exactly) and from saved copies; "
        "the 2024 results reproduced the earlier report, while the rule-baselines table in section 5 changed slightly when regenerated (for example the 5-minute reversal rule's after-cost Sharpe from &minus;55.04 to &minus;57.32 and its turnover from 105.0 to 105.6 times capital a day), probably because of simulator fixes made after the first run. That is unverified; all of those baselines lose money either way.</li>"
        "</ul>"
    )
