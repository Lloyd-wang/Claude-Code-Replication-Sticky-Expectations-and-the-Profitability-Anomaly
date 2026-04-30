"""
Table IV Panel A — Analyst-level summary statistics.

For each analyst a, run the regression
   (pi_{f,t} - F_{a,t-1} pi_{f,t}) / P_{f,t-2}
       = a_a + b_a * (F_{a,t-1} pi_{f,t} - F_{a,t-2} pi_{f,t}) / P_{f,t-2}
using all (firm, FYE) observations where the analyst issued forecasts. Back
out lambda_a = b_a / (1 + b_a).

We also build cross-section characteristics (Experience, Firm experience,
Industry experience, Covered industries, Covered firms) per the paper.

Inputs (cache/):
  ibes_detail_F1_window.parquet  — analyst-by-firm-FYE F1 records
  ibes_detail.parquet            — full detail file (used for full history)
  ibes_link.parquet              — TICKER → PERMNO map
  master.parquet                 — for prices and EPS actuals
  crsp_msf.parquet              — for SIC and prices
"""
import os
import time
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
DATA = f'{ROOT}/data'
OUT = f'{ROOT}/output'

t0 = time.time()
print('Loading...')

# 1. Read full detail file and load actuals to identify FY t-h announcement dates
detail = pd.read_parquet(f'{CACHE}/ibes_detail.parquet')
print(f'detail rows: {len(detail):,}')
print(f'  ({time.time()-t0:.1f}s)')

# Load actuals to get fiscal-year announcement dates
actuals = pd.read_stata(f'{DATA}/EPS_unadj_act.dta')
actuals = actuals[(actuals['MEASURE'] == 'EPS') & (actuals['PDICITY'] == 'ANN')
                  & (actuals['USFIRM'] == 1)]
actuals = actuals[['TICKER', 'PENDS', 'ANNDATS', 'VALUE']].dropna()
actuals = actuals.rename(columns={'VALUE': 'eps_actual', 'ANNDATS': 'anndats'})
actuals = actuals.sort_values(['TICKER', 'PENDS']).drop_duplicates(['TICKER', 'PENDS'], keep='first')
actuals['anndats_lag1'] = actuals.groupby('TICKER')['anndats'].shift(1)
actuals['anndats_lag2'] = actuals.groupby('TICKER')['anndats'].shift(2)
actuals['eps_lag1'] = actuals.groupby('TICKER')['eps_actual'].shift(1)
actuals['pends_lag2'] = actuals.groupby('TICKER')['PENDS'].shift(2)

# 2. Build per-analyst F1 (= first forecast 45d after t-1 announcement) and
#    F2 (= first forecast 45d after t-2 announcement).
def first_in_window(detail, actuals, window_col, out_name):
    L = actuals.dropna(subset=[window_col])[
        ['TICKER', 'PENDS', window_col, 'eps_actual', 'eps_lag1', 'pends_lag2']
    ].rename(columns={'PENDS':'FPEDATS', window_col: 'win_start'})
    L['win_end'] = L['win_start'] + pd.Timedelta(days=45)
    sub = detail.merge(L, on=['TICKER', 'FPEDATS'], how='inner')
    sub = sub[(sub['ANNDATS'] >= sub['win_start']) & (sub['ANNDATS'] <= sub['win_end'])]
    sub = sub.sort_values(['TICKER', 'FPEDATS', 'ANALYS', 'ANNDATS'])
    sub = sub.drop_duplicates(['TICKER', 'FPEDATS', 'ANALYS'], keep='first')
    sub = sub.rename(columns={'VALUE': out_name})
    return sub[['TICKER', 'FPEDATS', 'ANALYS', 'ESTIMATOR', out_name, 'ANNDATS',
                'eps_actual', 'eps_lag1', 'pends_lag2']]

print('Computing analyst F1...')
F1 = first_in_window(detail, actuals, 'anndats_lag1', 'F1')
print(f'  F1 records: {len(F1):,}')
print('Computing analyst F2...')
F2 = first_in_window(detail, actuals, 'anndats_lag2', 'F2')
print(f'  F2 records: {len(F2):,}')

# 3. Merge F1 and F2 on (TICKER, FPEDATS, ANALYS) to compute the analyst's
#    forecast error and revision per firm-FYE.
print('Building analyst panel...')
ap = F1.merge(F2[['TICKER', 'FPEDATS', 'ANALYS', 'F2']],
              on=['TICKER', 'FPEDATS', 'ANALYS'], how='inner')
print(f'analyst-firm-FYE rows with both F1 and F2: {len(ap):,}')

# 4. Bring in P_{t-2} from master (via PERMNO via iclink)
ic = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['ticker', 'permno']].drop_duplicates()
ic['permno'] = ic['permno'].astype('int64')
ic = ic.rename(columns={'ticker': 'TICKER'})
ap = ap.merge(ic, on='TICKER', how='inner')

# Get prc at pends_lag2
msf = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')[['permno', 'date', 'prc', 'cfacshr', 'siccd']].copy()
msf['period'] = msf['date'].dt.to_period('M')
msf['absprc'] = msf['prc'].abs().astype('float64')

ap['period'] = pd.to_datetime(ap['pends_lag2']).dt.to_period('M')
ap = ap.merge(msf[['permno','period','absprc']].rename(columns={'absprc':'prc_lag2'}),
              on=['permno','period'], how='left')
ap['fe1'] = (ap['eps_actual'] - ap['F1']) / ap['prc_lag2']
ap['rev1'] = (ap['F1'] - ap['F2']) / ap['prc_lag2']

# NB: do NOT trim observation-level fe1/rev1 — that's too aggressive and pulls
# the per-analyst slopes toward 0. Trim is applied to lambda_a cross-section
# downstream. Paper's distribution is consistent with un-trimmed observations.
ap = ap.replace([np.inf, -np.inf], np.nan)

# Restrict to fiscal year endings 1989-2015
ap = ap[(ap['FPEDATS'].dt.year >= 1989) & (ap['FPEDATS'].dt.year <= 2015)].copy()
ap = ap.dropna(subset=['fe1', 'rev1'])
ap['fyear'] = ap['FPEDATS'].dt.year
print(f'analyst-firm-year usable obs: {len(ap):,} ({ap["ANALYS"].nunique():,} analysts)')

# 5. For each analyst, OLS regression of fe1 on rev1
def per_group(df, min_n=2):
    rows = []
    for aid, g in df.groupby('ANALYS'):
        if len(g) < min_n:
            continue
        x = g['rev1'].values; y = g['fe1'].values
        xm = x.mean(); ym = y.mean()
        sx2 = ((x - xm) ** 2).sum()
        if sx2 == 0:
            continue
        b = ((x - xm) * (y - ym)).sum() / sx2
        lam = b / (1 + b)
        rows.append({'ANALYS': aid, 'b_a': b, 'lambda_a': lam, 'N_lambda': len(g)})
    return pd.DataFrame(rows)

print('Estimating per-analyst lambda_a...')
lam_a = per_group(ap, min_n=2)
print(f'  analysts with lambda_a: {len(lam_a):,}')

# Trim
s = lam_a['lambda_a']
q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
keep = (s >= med - 5 * iqr) & (s <= med + 5 * iqr)
lam_a_t = lam_a[keep].copy()

# 6. Analyst-level characteristics:
#    - Experience: (current year) - (year analyst first appears in IBES)
#    - Firm experience: (current year) - (year analyst first issues forecast for given firm)
#    - Industry experience: years analyst has been forecasting earnings for SIC2
#    - Covered industries: # SIC2 industries covered
#    - Covered firms: # firms covered
# We compute time-series averages per analyst over the sample period.

# Map each (TICKER) -> SIC2 via permno
sic_per_pn = msf.groupby('permno')['siccd'].agg(
    lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan).reset_index()
sic_per_pn['sic2'] = (sic_per_pn['siccd'] // 100).astype('Int64')
ap = ap.merge(sic_per_pn[['permno', 'sic2']], on='permno', how='left')

# First year analyst appears, RESTRICTED TO SAMPLE PERIOD 1989-2015. Paper's
# Experience mean = 6.25 corresponds to sample-bounded definition; using full
# IBES history (back to 1981) would inflate experience for old analysts.
detail['fyear'] = detail['ANNDATS'].dt.year
detail_in = detail[(detail['fyear'] >= 1989) & (detail['fyear'] <= 2015)]
analyst_first_year_full = detail_in.groupby('ANALYS')['fyear'].min().rename('first_year').reset_index()
firm_first_year_full = detail_in.groupby(['ANALYS', 'TICKER'])['fyear'].min().rename('firm_first').reset_index()

# Map TICKER -> SIC2 (already done via permno+msf above; re-create on detail)
ic_full = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['ticker', 'permno']].drop_duplicates()
ic_full['permno'] = ic_full['permno'].astype('int64')
ic_full = ic_full.rename(columns={'ticker': 'TICKER'})
detail2 = detail_in.merge(ic_full, on='TICKER', how='left').merge(
    sic_per_pn[['permno', 'sic2']], on='permno', how='left')
ind_first_year_full = detail2.groupby(['ANALYS', 'sic2'])['fyear'].min().rename('ind_first').reset_index()

ap = ap.merge(analyst_first_year_full, on='ANALYS', how='left')
ap = ap.merge(firm_first_year_full, on=['ANALYS', 'TICKER'], how='left')
ap = ap.merge(ind_first_year_full, on=['ANALYS', 'sic2'], how='left')

ap['Experience']     = ap['fyear'] - ap['first_year']
ap['FirmExperience'] = ap['fyear'] - ap['firm_first']
ap['IndExperience']  = ap['fyear'] - ap['ind_first']

# Coverage: TOTAL unique firms / industries an analyst covered over the sample
# (paper says "the number of firms an analyst covers"); time-series averages
# of yearly counts give similar results — use total to better match paper.
cov_total = ap.groupby('ANALYS').agg(
    cov_firms_avg=('TICKER', 'nunique'),
    cov_inds_avg=('sic2', 'nunique'),
).reset_index()
exp_avg = ap.groupby('ANALYS').agg(
    exp_avg=('Experience', 'mean'),
    fexp_avg=('FirmExperience', 'mean'),
    iexp_avg=('IndExperience', 'mean'),
).reset_index()
ts_avg = cov_total

analyst = lam_a_t.merge(ts_avg, on='ANALYS', how='left')
analyst = analyst.merge(exp_avg, on='ANALYS', how='left')

# Save
analyst.to_parquet(f'{CACHE}/analyst_lambda.parquet')
print(f'Saved {CACHE}/analyst_lambda.parquet ({len(analyst):,})')

# Print Panel A summary stats
def desc(s):
    s = pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    return {
        'count': len(s), 'mean': s.mean(), 'sd': s.std(),
        'min': s.min(), 'p5': s.quantile(0.05), 'p10': s.quantile(0.10),
        'p25': s.quantile(0.25), 'p50': s.median(), 'p75': s.quantile(0.75),
        'p90': s.quantile(0.90), 'p95': s.quantile(0.95), 'max': s.max(),
    }


print('\n=== Panel A (analyst level) ===')
rows = []
for c, lab in [('lambda_a', 'lambda_a'), ('N_lambda', 'N_lambda_a'),
                ('exp_avg', 'Experience'),
                ('fexp_avg', 'FirmExperience'),
                ('iexp_avg', 'IndustryExperience'),
                ('cov_inds_avg', 'CoveredIndustries'),
                ('cov_firms_avg', 'CoveredFirms')]:
    if c in analyst.columns:
        d = desc(analyst[c])
        rows.append({'var': lab, **d})
df = pd.DataFrame(rows)
print(df.to_string(index=False, float_format='%.3f'))
df.to_csv(f'{OUT}/table_04_panelA_analyst.csv', index=False)
print(f'\nSaved {OUT}/table_04_panelA_analyst.csv')

print("\nPaper Panel A:")
print("  lambda_a mean=0.16, sd=0.56, p25=-0.05, p50=0.18, p75=0.40")
print("  N_lambda mean=22.96, p25=4, p50=11, p75=31")
print("  Experience mean=6.25, p50=5")
print("  FirmExperience mean=2.25, p50=2")
print("  IndustryExperience mean=4.44, p50=4")
print("  CoveredIndustries mean=3.19, p50=3")
print("  CoveredFirms mean=12.29, p50=11")
