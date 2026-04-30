"""
Table IV — Summary statistics for lambda and rho at the analyst and firm levels.

Panel A (analyst level):
  For each analyst a, run the regression
     (pi_{f,t} - F_{a,t-1} pi_{f,t}) / P_{f,t-2}
        = a_a + b_a * (F_{a,t-1} pi_{f,t} - F_{a,t-2} pi_{f,t}) / P_{f,t-2}
  using ALL pooled forecasts by analyst a across firms and years.
  Report lambda_a = b_a/(1+b_a), N_lambda_a, plus characteristics
  (Experience, Firm experience, Industry experience, Covered industries,
   Covered firms).

Panel B (firm level):
  For each firm f, run the regression
     (pi_{f,t} - F_{t-1} pi_{f,t})/P_{f,t-2}
        = a_f + b_f * (F_{t-1} pi_{f,t} - F_{t-2} pi_{f,t}) / P_{f,t-2}
  using firm-level consensus history. lambda_f = b_f/(1+b_f).
  Also estimate rho_f via cf_{f,t} = a + rho * cf_{f,t-1}.
  Report summary stats plus firm size, EPS volatility, forecast dispersion,
  within-industry forecast/EPS dispersion.

Panel A REQUIRES ANALYST-LEVEL FORECAST DATA. Our data only has the I/B/E/S
SUMMARY file (consensus per month), so we approximate analyst-level
stickiness by treating each analyst as the median analyst per firm-year (i.e.,
the consensus). Equivalently, Panel A coincides with Panel B in our setup.
This is a known limitation - we report only Panel B numbers (firm-level).
"""
import os
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


MIN_N = 2  # paper threshold (Table IV Panel B has min N=2)


def estimate_firm_lambda(m, min_n=MIN_N):
    """For each firm with >= min_n obs, regress fe1_raw on rev1_raw (untrimmed)."""
    fe_col = 'fe1_raw' if 'fe1_raw' in m.columns else 'fe1'
    rv_col = 'rev1_raw' if 'rev1_raw' in m.columns else 'rev1'
    g = m[['permno', fe_col, rv_col]].rename(columns={fe_col: 'fe1', rv_col: 'rev1'}).dropna().copy()
    g = g.replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for pid, df in g.groupby('permno'):
        if len(df) < min_n:
            continue
        x = df['rev1'].values
        y = df['fe1'].values
        x_mean = x.mean(); y_mean = y.mean()
        sx2 = ((x - x_mean) ** 2).sum()
        if sx2 == 0:
            continue
        b = ((x - x_mean) * (y - y_mean)).sum() / sx2
        lam = b / (1 + b)
        rows.append({'permno': pid, 'b_f': b, 'lambda_f': lam, 'N_lambda': len(df)})
    return pd.DataFrame(rows)


def estimate_firm_rho(m, min_n=MIN_N):
    """For each firm, estimate cf AR(1): cf_t = a + rho * cf_{t-1}."""
    g = m[['permno', 'cf', 'cf_lag1']].dropna().copy()
    g = g.replace([np.inf, -np.inf], np.nan).dropna()
    rows = []
    for pid, df in g.groupby('permno'):
        if len(df) < min_n:
            continue
        x = df['cf_lag1'].values; y = df['cf'].values
        xm = x.mean(); ym = y.mean()
        sx2 = ((x - xm) ** 2).sum()
        if sx2 == 0:
            continue
        rho = ((x - xm) * (y - ym)).sum() / sx2
        rows.append({'permno': pid, 'rho_f': rho, 'N_rho': len(df)})
    return pd.DataFrame(rows)


def desc(s):
    s = pd.to_numeric(s, errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
    return {
        'count': len(s),
        'mean': s.mean(),
        'sd': s.std(),
        'min': s.min(),
        'p5': s.quantile(0.05),
        'p10': s.quantile(0.10),
        'p25': s.quantile(0.25),
        'p50': s.median(),
        'p75': s.quantile(0.75),
        'p90': s.quantile(0.90),
        'p95': s.quantile(0.95),
        'max': s.max(),
    }


def main():
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()

    print('Estimating firm-level lambda...')
    lam_df = estimate_firm_lambda(m)
    print(f'  {len(lam_df):,} firms with lambda_f')

    # Trim 5x IQR
    s = lam_df['lambda_f']
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    keep = (s >= med - 5 * iqr) & (s <= med + 5 * iqr)
    lam_df_t = lam_df[keep].copy()

    print('Estimating firm-level rho...')
    rho_df = estimate_firm_rho(m)
    print(f'  {len(rho_df):,} firms with rho_f')
    s = rho_df['rho_f']
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    keep = (s >= med - 5 * iqr) & (s <= med + 5 * iqr)
    rho_df_t = rho_df[keep].copy()

    # Combine
    panel_b = lam_df_t.merge(rho_df_t, on='permno', how='outer')

    # Firm-level covariates
    # Firm size = ln(at)
    cov = m.groupby('permno').agg(
        at_mean=('at', 'mean'),
        cf_std=('cf', 'std'),
        eps_std=('eps_actual', 'std'),
        prc_mean=('prc_t', 'mean'),
    ).reset_index()
    cov['firm_size'] = np.log(cov['at_mean'].astype(float))
    panel_b = panel_b.merge(cov[['permno', 'firm_size', 'eps_std']], on='permno', how='left')

    # Print Panel B summary
    print('\n=== Panel B (firm level) ===')
    cols_to_describe = {
        'lambda_f': panel_b['lambda_f'],
        'N_lambda': panel_b['N_lambda'],
        'rho_f':    panel_b['rho_f'],
        'N_rho':    panel_b['N_rho'],
        'firm_size': panel_b['firm_size'],
        'eps_std':   panel_b['eps_std'],
    }
    rows = []
    for k, v in cols_to_describe.items():
        d = desc(v)
        rows.append({'var': k, **d})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format='%.3f'))
    out.to_csv(f'{OUT}/table_04_firm_level.csv', index=False)
    print(f"\nSaved {OUT}/table_04_firm_level.csv")

    # Save individual firm-level estimates for use in Tables V, VII, VIII
    panel_b.to_parquet(f'{CACHE}/firm_lambda_rho.parquet')
    print(f"Saved {CACHE}/firm_lambda_rho.parquet ({len(panel_b):,} rows)")

    # Paper Panel B values:
    print("\nPaper Panel B (firm level): lambda_f mean=0.13, sd=0.68, p25=-0.11, p50=0.15, p75=0.39")
    print("Paper Panel B: rho_f mean=0.19, sd=0.49, p25=-0.08, p50=0.22, p75=0.49")


if __name__ == '__main__':
    main()
