# Replication: Sticky Expectations and the Profitability Anomaly (BKLT 2019)

This repository replicates the main empirical results (Tables I–VIII, Figures 1–3) of:

> Bouchaud, J.-P., Krüger, P., Landier, A., & Thesmar, D. (2019). **Sticky expectations and the profitability anomaly.** *Journal of Finance*, 74(2), 639–674. [https://doi.org/10.1111/jofi.12734](https://doi.org/10.1111/jofi.12734)

- All eight tables and three figures are reproduced. Quantitative match is close throughout — the implied stickiness parameter λ ≈ 0.13, the firm-level λ_f cross-section, the within-industry EPS-dispersion coefficient (-1.91 vs paper -2.01), and the Monte Carlo t-stats under H₀ all reproduce to within 5–10% of paper magnitudes. Remaining gaps are documented in [`REPLICATION_PROCESS.md`](REPLICATION_PROCESS.md).

## About This Project

This replication was developed collaboratively with **[Claude Code](https://claude.ai/claude-code)** (Anthropic), as an experiment in AI-assisted replication of empirical asset pricing research. All Python scripts — from IBES detail-file processing to the Monte Carlo Figure 3 simulation — were authored through iterative human–AI dialogue. The original paper served as the reference; the authors' replication code (linked from the JF supplement) was not consulted.

**Disclaimer**: This repository is intended solely for **academic and educational purposes**. It is an independent replication effort and is not affiliated with or endorsed by the original authors. No proprietary data is distributed; users must obtain their own data access through WRDS.

## Replication Summary

All 8 tables and 3 figures from the paper are reproduced. Major qualitative findings — that analysts under-react to past profitability, that the implied stickiness λ ≈ 0.13–0.14, that the profitability anomaly is concentrated in firms followed by stickier analysts and firms with more persistent cash flows — replicate cleanly. Numerical agreement is excellent for Tables I, III, IV-B, V-B (firm size, within-industry EPS dispersion), VI, VIII (Δcf), Figure 3 (Monte Carlo). It is weaker for Table II `cf` magnitudes (~1.5×) and a handful of Panel A coefficients in Table V — likely reflecting sample-construction differences (universe restriction, finer outlier handling).

## Replicated Results

| Output                       | Paper Reference   | Description                                                          |
|------------------------------|-------------------|----------------------------------------------------------------------|
| Table I                      | Section II        | Summary statistics for the I/B/E/S forecast-error sample             |
| Table II                     | Section II.B      | Profitability and momentum quintile-portfolio alphas                 |
| Table III                    | Section III.A.1   | Pooled estimates of expectation stickiness λ                         |
| Table IV (Panels A & B)      | Section III.A.2   | Distribution of analyst-level λ_a and firm-level λ_f, ρ_f            |
| Table V (Panels A & B)       | Section III.A.2   | Cross-sectional regressions of λ_a (λ_f) on analyst (firm) traits    |
| Table VI                     | Section III.B     | Forecast errors regressed on cf, Δcf, mom (Proposition 2)            |
| Table VII                    | Section III.C.1   | Anomaly alphas double-sorted on λ_f                                  |
| Table VIII                   | Section III.C.2   | Anomaly alphas double-sorted on ρ_f                                  |
| Figure 1                     | Section III.A.1   | Forecast errors as a function of forecast revisions                  |
| Figure 2                     | Section III.B     | Forecast error vs cash flow                                          |
| Figure 3                     | Section IV        | Monte Carlo distribution of t-stats under H₀ of rational expectations |

## Project Structure

```
replication/                   Repository root
├── README.md                  This file
├── REPLICATION_PROCESS.md     Detailed methodology and refinement log
├── data/                      Raw data (gitignored; user must populate)
│   ├── EPS_unadj_act.dta
│   ├── EPS_unadj_forecast.dta
│   ├── IBES detail history.dta
│   └── iclink_updated.dta
├── scripts/                   Python pipeline
│   ├── 00b_prep_ibes_detail.py    IBES detail consensus construction
│   ├── 01_pull_wrds.py            CRSP/Compustat/FF download
│   ├── 02b_build_master_detail.py Firm-FYE master panel
│   ├── _returns_helpers.py        Shared utilities for portfolio sorts
│   ├── table_01_summary.py
│   ├── table_02_anomalies.py
│   ├── table_03_stickiness.py
│   ├── table_04_lambda_summary.py
│   ├── table_04b_panel_A_analyst.py
│   ├── table_05b_explain_lambda_full.py
│   ├── table_06_fe_signals.py
│   ├── table_07_double_lambda.py
│   ├── table_08_double_rho.py
│   ├── figure_01_fe_rev.py
│   ├── figure_02_fe_cf.py
│   ├── figure_03_simulation.py
│   └── figure_03b_simulation_ourcal.py
├── cache/                     Intermediate parquet files (built by scripts)
└── output/                    Final tables and figures
    ├── tables_formatted.txt   Plain-text tables in paper style
    ├── tables_formatted.tex   Compileable LaTeX tables
    ├── table_01_summary.csv
    ├── table_02_anomalies.csv
    ├── ...
    ├── figure_01_fe_rev.png   .csv
    ├── figure_02_fe_cf.png    .csv
    ├── figure_03_simulation.png  .csv
    └── figure_03b_simulation_ourcal.png  .csv
```

## Data Requirements

All data must be obtained independently by users with appropriate access. **No data files are included in this repository.**

### Manually obtained (place in `data/`)

| File                          | Source              | Description                                |
|-------------------------------|---------------------|--------------------------------------------|
| `IBES detail history.dta`     | IBES via WRDS       | Per-analyst EPS forecasts (~25.6 M rows)   |
| `EPS_unadj_act.dta`           | IBES via WRDS       | Unadjusted actual EPS                      |
| `iclink_updated.dta`          | WRDS                | IBES TICKER ↔ CRSP PERMNO link             |

### Downloaded via `01_pull_wrds.py`

Requires a [WRDS](https://wrds-www.wharton.upenn.edu/) account.

| Source         | Dataset                  | Description                                       |
|----------------|--------------------------|---------------------------------------------------|
| CRSP           | `msf`                    | Monthly stock file (returns, prices, shrout, cfacshr) |
| CRSP           | `msenames`               | Share/exchange/SIC codes by date range            |
| CRSP/Compustat | `ccmxpf_lnkhist`         | PERMNO ↔ GVKEY link                               |
| Compustat      | `funda` (annual)         | `oancf`, `at`, `prcc_f`                           |
| Compustat      | `fundq` (quarterly)      | `rdq` (earnings announcement date)                |
| Fama & French  | `factors_monthly`        | MKTRF, SMB, HML, UMD, RF                          |

## How to Run

### 1. Set up environment

```bash
pip install pandas numpy scipy statsmodels wrds matplotlib pyarrow
```

### 2. Provide data

Place the four IBES files in `data/`. Configure WRDS credentials (a `~/.pgpass`
entry is the simplest way; or `wrds.Connection(wrds_username=...)`).

### 3. Build the cache

```bash
python scripts/00b_prep_ibes_detail.py     # ~1 min — process detail file
python scripts/01_pull_wrds.py             # ~5 min — pull WRDS data
python scripts/02b_build_master_detail.py  # ~10 sec — assemble firm-FYE panel
```

### 4. Generate tables and figures

Each script can be run independently:

```bash
python scripts/table_01_summary.py
python scripts/table_02_anomalies.py
python scripts/table_03_stickiness.py
python scripts/table_04_lambda_summary.py
python scripts/table_04b_panel_A_analyst.py
python scripts/table_05b_explain_lambda_full.py
python scripts/table_06_fe_signals.py
python scripts/table_07_double_lambda.py
python scripts/table_08_double_rho.py
python scripts/figure_01_fe_rev.py
python scripts/figure_02_fe_cf.py
python scripts/figure_03_simulation.py
python scripts/figure_03b_simulation_ourcal.py    # robustness with own calibration
```

Outputs land in `output/`. Tables I–VIII can be viewed in
[`output/tables_formatted.txt`](output/tables_formatted.txt) (plain text in
paper style) or compiled from [`output/tables_formatted.tex`](output/tables_formatted.tex).

## Methodology Notes

- **Consensus construction (Sec II.A).** For every (firm, FYE), each analyst's
  *first* forecast issued in the 45-day window after the FY t-h announcement
  is retained, and the median across analysts gives the consensus
  $F_{t-h}\pi_{f,t}$. This requires the IBES *detail* file (the summary file
  is pre-aggregated monthly and cannot reproduce the 45-day window rule).
- **Share-basis adjustment.** Following Diether–Malloy–Scherbina and
  Robinson–Glushkov, raw forecasts and actuals are placed on the same share
  basis using CRSP's cumulative-share factor: `F_adj = F × cfacshr_anndats /
  cfacshr_at_statpers`.
- **5×IQR trim.** Applied to **levels** (cf, Δcf, trend, F/p, π/p, fe, rev for
  pooled regressions) and to the **cross-sections** of estimated λ_a, λ_f.
  Critically, *not* applied to fe/rev observations prior to per-analyst /
  per-firm OLS — observation-level trim there attenuates per-firm slopes and
  pulls λ_f, λ_a sharply toward zero.
- **NYSE-only breakpoints.** Universe is top-3000 by previous-June market cap
  with prc_{t-1} > $5; quintile cutoffs are computed using NYSE-listed firms
  only (paper's standard practice).
- **Newey-West (12 lags)** standard errors for portfolio-return regressions;
  double-clustered at firm and year for cross-sectional fe-on-rev regressions.
- **Sample-bounded analyst Experience.** The "year analyst first appeared" is
  taken as the first year within the 1989–2015 sample (rather than the full
  IBES history back to 1981), matching paper's reported mean of 6.25 years.

## Citation

If you use or reference this replication code, please cite the original paper:

```bibtex
@article{BKLT2019,
  title     = {Sticky Expectations and the Profitability Anomaly},
  author    = {Bouchaud, Jean-Philippe and Krüger, Philipp and Landier, Augustin and Thesmar, David},
  journal   = {Journal of Finance},
  volume    = {74},
  number    = {2},
  pages     = {639--674},
  year      = {2019},
  doi       = {10.1111/jofi.12734}
}
```

## License

This replication code is released under the [MIT License](LICENSE). The
original paper, data, and any authors' replication materials remain the
intellectual property of their respective owners.
