"""
Table I — Summary statistics for the I/B/E/S earnings forecast sample.

Per Bouchaud et al. (2019), the table reports descriptive statistics for:
  (pi_t  - F_{t-1} pi_t)/P_{t-2}      one-year-ahead forecast error
  (pi_t  - F_{t-2} pi_t)/P_{t-2}      two-year-ahead forecast error
  (F_{t-1} pi_t - F_{t-2} pi_t)/P_{t-2}  one-year revision
  (F_{t-2} pi_t - F_{t-3} pi_t)/P_{t-3}  two-year revision
  (pi_{t-1} - pi_{t-2})/P_{t-2}       trend in earnings
  (pi_{t-2} - pi_{t-3})/P_{t-3}       lagged trend
  cf  = oancf / at
  dcf = year-over-year change in cf
  mom = cumulative return between months t-12 and t-2

We use the master panel (1989-2015 fiscal year endings) for the first eight
variables. mom is built using monthly CRSP returns merged onto firm-fiscal-years
sampled at the firm's fiscal-year-end.
"""
import os
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'
os.makedirs(OUT, exist_ok=True)


def main():
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()

    # also need lagged trend (pi_{t-2} - pi_{t-3})/P_{t-3}
    m['trend_lag'] = (m['eps_lag2'] - m['eps_lag3']) / m['prc_lag3']
    # 5x IQR trim
    s = pd.Series(pd.to_numeric(m['trend_lag'], errors='coerce')).replace([np.inf, -np.inf], np.nan)
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
    m['trend_lag'] = s.values

    # Monthly mom signal at fiscal year end: cumulative return months t-12 .. t-2
    msf = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')
    msf = msf[['permno', 'date', 'ret']].copy()
    msf['date_m'] = msf['date'].dt.to_period('M')

    # For each (permno, PENDS), compute cum return in months [PENDS-12, PENDS-2]
    rec = m[['permno', 'PENDS']].drop_duplicates().reset_index(drop=True)
    rec['endp']   = rec['PENDS'].dt.to_period('M') - 2
    rec['startp'] = rec['PENDS'].dt.to_period('M') - 12

    # Build a long index of (permno, period) -> log return for fast cumprod
    msf['lr'] = np.log1p(pd.to_numeric(msf['ret'], errors='coerce'))
    by_p = msf.dropna(subset=['lr']).groupby('permno')

    moms = np.full(len(rec), np.nan)
    for i, (pn, sp, ep) in enumerate(zip(rec['permno'].values,
                                          rec['startp'].values,
                                          rec['endp'].values)):
        try:
            grp = by_p.get_group(pn)
        except KeyError:
            continue
        mask = (grp['date_m'] >= sp) & (grp['date_m'] <= ep)
        sub = grp.loc[mask, 'lr']
        if len(sub) >= 6:
            moms[i] = float(np.expm1(sub.sum()))
    rec['mom'] = moms
    m = m.merge(rec[['permno', 'PENDS', 'mom']], on=['permno', 'PENDS'], how='left')

    # 5x IQR trim for mom
    s = pd.Series(m['mom'].astype(float))
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    med = s.median()
    s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
    m['mom'] = s.values

    # Restrict to the forecast sample (rows with one-year-ahead consensus formed)
    m = m[m['fe1'].notna()].copy()
    print(f"Sample restricted to fe1-present rows: {len(m):,}")

    # Build Table I summary
    cols = [
        ('fe1', '(pi - F_{t-1}pi)/P_{t-2}'),
        ('fe2', '(pi - F_{t-2}pi)/P_{t-2}'),
        ('rev1', '(F_{t-1}pi - F_{t-2}pi)/P_{t-2}'),
        ('rev2', '(F_{t-2}pi - F_{t-3}pi)/P_{t-3}'),
        ('trend', '(pi_{t-1} - pi_{t-2})/P_{t-2}'),
        ('trend_lag', '(pi_{t-2} - pi_{t-3})/P_{t-3}'),
        ('cf', 'cf = oancf/at'),
        ('dcf', 'dcf'),
        ('mom', 'mom'),
    ]
    rows = []
    for c, lab in cols:
        s = pd.to_numeric(m[c], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
        if len(s) == 0:
            continue
        rows.append({
            'variable': lab,
            'count': len(s),
            'mean': s.mean(),
            'sd':   s.std(),
            'min':  s.min(),
            'p25':  s.quantile(0.25),
            'p50':  s.median(),
            'p75':  s.quantile(0.75),
            'max':  s.max(),
        })
    out = pd.DataFrame(rows)
    print(out.to_string(index=False, float_format='%.3f'))
    out.to_csv(f'{OUT}/table_01_summary.csv', index=False)
    print(f"\nSaved {OUT}/table_01_summary.csv")

    # Comparison table to paper
    paper = pd.DataFrame([
        ('(pi - F_{t-1}pi)/P_{t-2}',  54090, -0.006, 0.028, -0.130, -0.014, -0.001, 0.005, 0.126),
        ('(pi - F_{t-2}pi)/P_{t-2}',  54062, -0.015, 0.044, -0.225, -0.032, -0.007, 0.005, 0.207),
        ('(F_{t-1}pi - F_{t-2}pi)/P_{t-2}', 54090, -0.009, 0.029, -0.134, -0.020, -0.004, 0.004, 0.126),
        ('(F_{t-2}pi - F_{t-3}pi)/P_{t-3}', 16118, -0.006, 0.031, -0.145, -0.017, -0.003, 0.006, 0.138),
        ('(pi_{t-1} - pi_{t-2})/P_{t-2}', 45545, 0.002, 0.034, -0.149, -0.010, 0.004, 0.014, 0.157),
        ('(pi_{t-2} - pi_{t-3})/P_{t-3}', 39272, 0.003, 0.034, -0.150, -0.009, 0.005, 0.015, 0.157),
        ('cf = oancf/at',                51710, 0.079, 0.107, -0.599, 0.035, 0.082, 0.132, 0.699),
        ('dcf',                          51038, -0.001, 0.072, -0.381, -0.029, -0.001, 0.027, 0.381),
        ('mom',                          33636, 0.123, 0.431, -0.991, -0.131, 0.088, 0.316, 2.567),
    ], columns=['variable', 'count', 'mean', 'sd', 'min', 'p25', 'p50', 'p75', 'max'])
    paper.to_csv(f'{OUT}/table_01_paper.csv', index=False)
    print('\nPAPER VALUES:')
    print(paper.to_string(index=False, float_format='%.3f'))


if __name__ == '__main__':
    main()
