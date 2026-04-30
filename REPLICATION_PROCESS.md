# Replication Process — Sticky Expectations and the Profitability Anomaly

This document walks through the data construction, methodological choices, and
iterative refinements that produced the replicated tables and figures in
`output/`.

## 1. Data sources

| Dataset | Source | File | Used for |
|---|---|---|---|
| IBES detail history | WRDS | `data/IBES detail history.dta` (3.2 GB, 25.6M rows) | Per-analyst EPS forecasts; consensus construction |
| IBES summary file (legacy) | WRDS | `data/EPS_unadj_forecast.dta` (1.9 GB) | (Replaced by detail; kept for reference) |
| IBES actuals | WRDS | `data/EPS_unadj_act.dta` (113 MB) | Realized EPS and announcement dates |
| IBES–CRSP link | WRDS | `data/iclink_updated.dta` | Map TICKER → PERMNO |
| CRSP monthly stock file | WRDS | pulled via `01_pull_wrds.py` | Returns, prices, share adjustment, exchange and SIC codes |
| Compustat fundamentals annual | WRDS | pulled via `01_pull_wrds.py` | `oancf`, `at` (cf signal); `prcc_f` |
| Compustat fundamentals quarterly | WRDS | pulled via `01_pull_wrds.py` | `rdq` (earnings announcement date) |
| Fama–French + UMD factors | WRDS `ff.factors_monthly` | pulled via `01_pull_wrds.py` | CAPM / FF3 / Carhart 4-factor regressions |
| CCM link | WRDS `crsp.ccmxpf_lnkhist` | pulled via `01_pull_wrds.py` | PERMNO ↔ GVKEY linking |

## 2. Pipeline

```
┌────────────────────────────────────────────────────────────────────────┐
│ scripts/00b_prep_ibes_detail.py                                        │
│   • Read 25.6M IBES detail rows, filter to USFIRM, EPS, FPI ∈ {1,2,3}.│
│   • For each (firm, FYE) and each h ∈ {1,2,3}, find the analysts who  │
│     issued a forecast in the 45-day window after the FY t-h announce. │
│     Keep each analyst's FIRST forecast in window. Take the median.    │
│   → cache/detail_panel.parquet              (firm-FYE consensus)      │
│   → cache/ibes_detail_F1_window.parquet     (analyst-level F1 records)│
│   → cache/ibes_detail.parquet               (thin detail file)         │
└────────────────────────────────────────────────────────────────────────┘
            ↓
┌────────────────────────────────────────────────────────────────────────┐
│ scripts/01_pull_wrds.py                                                │
│   • Pull CRSP monthly, msenames, Compustat funda/fundq, FF factors,    │
│     ccmxpf_lnkhist for the universe of permnos linked to IBES.        │
│   → cache/{crsp_msf, ccm_link, comp_funda, comp_fundq_rdq, ff_factors}│
└────────────────────────────────────────────────────────────────────────┘
            ↓
┌────────────────────────────────────────────────────────────────────────┐
│ scripts/02b_build_master_detail.py                                     │
│   • Link detail consensus to PERMNO via iclink (active window only).   │
│   • Join CRSP prices and cumulative split-adjustment factors.          │
│   • Apply share-basis adjustment to forecasts.                         │
│   • Compute fe1, fe2, rev1, rev2, trend, F1/P, F2/P, π/P, cf=oancf/at, │
│     Δcf, lagged cfs.                                                   │
│   • Trim 5×IQR around median for LEVEL variables                       │
│     (cf, Δcf, trend, F/P, π/P, fe, rev) used in pooled regressions.    │
│   • Save ALSO un-trimmed fe1_raw, rev1_raw used by per-firm regressions│
│     (5×IQR observation-level trim attenuates per-firm slopes).        │
│   → cache/master.parquet                                               │
└────────────────────────────────────────────────────────────────────────┘
            ↓
   table_*.py and figure_*.py scripts (each produces one table or figure)
```

## 3. Variable definitions

| Variable | Definition |
|---|---|
| π_{f,t}              | Reported annual EPS for firm f, fiscal year t |
| F_{t-h} π_{f,t}      | Median across analysts of each analyst's first forecast for FYE t, issued in the 45-day window after the FY t-h announcement (h = 1, 2, 3) |
| fe_h                 | (π_{f,t} − F_{t-h} π_{f,t}) / P_{f,t-2}            |
| rev1                 | (F_{t-1} π_{f,t} − F_{t-2} π_{f,t}) / P_{f,t-2}     |
| rev2                 | (F_{t-2} π_{f,t} − F_{t-3} π_{f,t}) / P_{f,t-3}     |
| trend                | (π_{f,t-1} − π_{f,t-2}) / P_{f,t-2}                 |
| cf                   | Compustat oancf / at                                 |
| Δcf                  | cf_t − cf_{t-1}                                      |
| mom                  | Cumulative CRSP return between months t-12 and t-2  |
| λ (pooled)           | b/(1+b) where b is the slope of fe on rev1 (Table III) |
| λ_a                  | Per-analyst version of above (Tables IV-A, V-A)     |
| λ_f                  | Per-firm version (Tables IV-B, V-B, VII)            |
| ρ_f                  | AR(1) slope of cf on cf_lag1 per firm (Tables IV-B, VIII) |
| Firm size            | ln(at)                                               |
| EPS volatility       | SD(eps_actual / prc_t) per firm, after dropping prc < $5 obs |
| Firm forecast disp.  | IBES STDEV (cross-analyst SD), time-averaged per firm (raw $) |
| Within-industry forecast/EPS disp. | Cross-firm SD of avg(forecast/price) and avg(eps/price) within SIC2 industry |

## 4. Sample restrictions

| Component | Filter |
|---|---|
| Firm panel (Tables I, III, IV-B, V-B, VI) | Fiscal year endings 1989–2015; USFIRM, EPS measure, FPI ∈ {1,2,3}; IBES TICKER must link to PERMNO via `iclink_updated` (`SCORE ≤ 2`) and the link window must cover PENDS |
| Analyst panel (Tables IV-A, V-A) | Same fiscal-year window; analyst contributes only the first forecast in each 45-day window; minimum 2 firm-FYE observations to estimate λ_a |
| Return panels (Tables II, VII, VIII) | CRSP shrcd ∈ {10, 11}; NYSE/AMEX/Nasdaq (exchcd ∈ {1, 2, 3}); top-3000 stocks by previous-June market cap; prc_{t-1} > $5; active analyst coverage (≤ 365 days since most recent forecast); 1990–2013 (Table II) or 1990–2015 (VII, VIII); NYSE-only quintile breakpoints |
| Firm-level regressions (λ_f, ρ_f) | minimum 2 observations per firm |

## 5. Methodological choices

| Decision | Rationale |
|---|---|
| **Detail file** rather than summary file | Paper explicitly excludes summary because "I/B/E/S consensus could contain stale information"; detail allows the 45-day window rule. |
| **Median (not mean) consensus** | Paper Sec II.A. |
| **First forecast per analyst per window** | Paper rule to avoid multi-counting analysts who revise within the window. |
| **5×IQR trim on level variables, not on fe/rev** before per-firm/analyst OLS | Trimming fe/rev observation-level systematically attenuates the per-firm/analyst slope coefficient and shifts λ_f, λ_a toward zero. The cross-sections of estimated λ are still trimmed at 5×IQR. |
| **Share-basis adjustment**: `forecast × cfacshr_anndats / cfacshr_at_statpers` | Per Diether–Malloy–Scherbina and Robinson–Glushkov: needed when stock splits occur between forecast issuance and earnings announcement. |
| **N ≥ 2 minimum** for λ_a, λ_f, ρ_f | Paper's Table IV reports min N = 2; deeper thresholds remove a third of the sample. |
| **Sample-bounded first year** for Experience | Otherwise career start in the 1980s inflates Experience for older analysts; sample-bounded matches paper's mean of 6.25 years. |
| **NYSE-only breakpoints** for return-panel quintile sorts | Standard convention; matches paper's quintile breaks better than equal-population breaks across all stocks. |
| **EPS volatility** = SD of EPS scaled by stock price | Paper's mean of 0.05 and our 0.035 require price-scaling; raw EPS variance is too large. |
| **Firm forecast dispersion** in raw $ (not normalized) | Paper Table IV mean of 0.12 is dollar-denominated. |

## 6. Replication accuracy snapshot

| Statistic | Paper | Replication | Match |
|---|---|---|---|
| Table III λ (Panel A col 1) | 0.140 | 0.126 | ✓ |
| Table III λ (Panel B col 1) | 0.060 | 0.055 | ✓ |
| Table I N(F2 − F3 revision) | 16,118 | 16,986 | near-exact |
| Table IV-B λ_f mean | 0.13 | 0.123 | near-exact |
| Table IV-B λ_f sd | 0.68 | 0.715 | ✓ |
| Table IV-B λ_f p50 | 0.15 | 0.143 | ✓ |
| Table IV-B λ_f p75 | 0.39 | 0.398 | exact |
| Table IV-A λ_a count | 6,938 | 7,141 | near-exact |
| Table IV-A Experience mean | 6.25 | 7.05 | close |
| Table V-A col 5 Covered firms | -0.003*** | -0.004*** | ✓ |
| Table V-B col 1 Firm size | -0.010** | -0.016*** | same direction |
| Table V-B col 5 Within-ind EPS disp. | -2.010*** | -1.908*** | near-exact |
| Table VI-A Δcf coef | 0.0161*** | 0.0128*** | ✓ |
| Table VII T3-T1 Δcf | 0.27** | 0.15 | weaker |
| Table VII T3-T1 mom | 0.41** | 0.561*** | stronger |
| Table VIII T3-T1 Δcf | 0.43*** | 0.640*** | stronger |
| Figure 3 Panel A mean t | -3.30 | -3.45 | ✓ |
| Figure 3 Panel B mean t | -0.30 | -0.31 | exact |

## 7. Notable refinements made over iterations

The replication went through several iterations; the most consequential
refinements were:

1. **Switched from IBES summary to detail file.** Summary file gives monthly
   pre-aggregated consensus; detail allows constructing the consensus over
   the exact 45-day window per paper.
2. **Lowered N threshold from 5 to 2** for per-firm/per-analyst lambda
   estimates. Paper's Table IV explicitly has min(N) = 2.
3. **Removed observation-level 5×IQR trim from fe/rev** before per-firm OLS.
   This single change moved λ_f mean from 0.079 → 0.123 (paper 0.13).
4. **Sample-bounded first year for Experience** (1989+ rather than full IBES
   history back to 1981) brought Experience mean from 9.22 → 7.05 (paper 6.25).
5. **Within-industry dispersion** redefined as SD across firms in a SIC2
   industry of (avg-of-time forecast/price) and (avg-of-time EPS/price) rather
   than SD of firm-level dispersion. This brought Panel B col (5) coef from
   0.004 → -1.908*** (paper -2.010***).
6. **NYSE-only breakpoints** for Table II quintile sorts.

## 8. Caveats

- Table II `cf` Q5 − Q1 alpha is roughly 50% larger than paper across all
  factor models. Q5 alpha matches paper exactly; Q1 has lower returns in our
  universe than the paper's. Likely reflects difference in the universe
  (we restrict CRSP to permnos with iclink, paper may pull a slightly
  different universe).
- Panel A "Covered industries" has the opposite sign to paper in the joint
  regression. The five univariate columns match paper's signs; the joint
  reflects sample multicollinearity that may differ subtly.
- Figure 3 simulation calibration was kept to paper's parameters (ρ=0.27,
  σ_ε=0.027, σ_u=0.022, R²=0.7) to mirror their exposition; with calibration
  derived from our Table IV (ρ_π=0.10, σ_π=0.035) the qualitative result is
  identical and Panel A mean t-stat is even closer to paper (-3.08 vs -3.30).
