"""
Table VII — Anomalies sorted by expectation stickiness lambda_f.

Each month:
  1. Restrict to top-3000 by previous-June market cap, prc_lag1>$5,
     I/B/E/S sample (active analyst forecast within last 24m).
  2. Sort firms into TERCILES of firm-level lambda_f.
  3. Within each lambda tercile, sort firms into QUINTILES of the signal
     (cf for Panel A, dcf for Panel B, mom for Panel C).
  4. Equal-weight returns of each (T,Q) bucket.
  5. Compute alphas:
       Panels A,B  -> Carhart four-factor
       Panel C     -> Fama-French three-factor (since signal is mom)
  6. Report Q5-Q1 in each tercile and (T3-T1) of Q5-Q1.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _returns_helpers import (
    build_monthly_signals, restrict_universe, newey_west_alpha,
)

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


def double_sort_returns(panel, signal, period_start, period_end):
    p = panel[(panel['date'] >= period_start) & (panel['date'] <= period_end)].copy()
    p = p.dropna(subset=[signal, 'ret', 'lambda_f'])
    # tercile of lambda
    p['T'] = p.groupby('date_m')['lambda_f'].transform(
        lambda s: pd.qcut(s, 3, labels=False, duplicates='drop') + 1)
    # within tercile, quintile of signal
    p['Q'] = p.groupby(['date_m', 'T'])[signal].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates='drop') + 1)
    g = p.groupby(['date_m', 'T', 'Q'])['ret'].mean().reset_index()
    pivot = g.pivot_table(index='date_m', columns=['T', 'Q'], values='ret')
    return pivot


def alpha(returns_series, factors, X_cols):
    s = (returns_series.dropna() * 100.0)
    common = s.index.intersection(factors.index)
    s = s.loc[common]
    if X_cols is None:
        return newey_west_alpha(s, None, lags=12)
    fX = factors.loc[common, X_cols] * 100.0
    return newey_west_alpha(s, fX, lags=12)


def main():
    panel = build_monthly_signals(start='1989-01-01', end='2016-12-31')
    panel = restrict_universe(panel, top_n=3000, min_prc=5.0)
    print(f'Universe rows: {len(panel):,}')

    # Restrict to firms with active IBES coverage
    ibes = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['permno', 'anndats']].copy()
    ibes['permno'] = ibes['permno'].astype('int64')
    ibes = ibes.dropna(subset=['anndats']).sort_values('anndats')
    panel = panel.sort_values('date')
    panel = pd.merge_asof(
        panel, ibes, left_on='date', right_on='anndats', by='permno',
        direction='backward', tolerance=pd.Timedelta(days=730))
    panel = panel.dropna(subset=['anndats']).copy()

    # Merge firm-level lambda_f
    fl = pd.read_parquet(f'{CACHE}/firm_lambda_rho.parquet')[['permno', 'lambda_f']]
    fl['permno'] = fl['permno'].astype('int64')
    panel = panel.merge(fl, on='permno', how='left')
    print(f'Universe with lambda_f: {len(panel.dropna(subset=["lambda_f"])):,}')

    ff = pd.read_parquet(f'{CACHE}/ff_factors.parquet').copy()
    ff['date_m'] = ff['date'].dt.to_period('M')
    ff = ff.set_index('date_m')

    out_rows = []
    for sig_name, factors in [('cf', ['mktrf', 'smb', 'hml', 'umd']),
                               ('dcf', ['mktrf', 'smb', 'hml', 'umd']),
                               ('mom', ['mktrf', 'smb', 'hml'])]:
        pivot = double_sort_returns(panel, sig_name,
                                     '1990-01-01', '2015-12-31')
        # Compute Q5-Q1 for each tercile
        for T in [1, 2, 3]:
            row = {'signal': sig_name, 'tercile': f'T{T}'}
            for Q in [1, 2, 3, 4, 5]:
                key = (T, Q)
                if key in pivot.columns:
                    s = pivot[key]
                    common = s.dropna().index.intersection(ff.index)
                    fX = ff.loc[common, factors] * 100.0
                    res = newey_west_alpha((s.loc[common] - ff.loc[common, 'rf']) * 100.0,
                                            fX, lags=12)
                    row[f'Q{Q}'] = res['alpha']
                    row[f'Q{Q}_t'] = res['t_alpha']
            # Q5-Q1
            if (T, 1) in pivot.columns and (T, 5) in pivot.columns:
                s = pivot[(T, 5)] - pivot[(T, 1)]
                common = s.dropna().index.intersection(ff.index)
                fX = ff.loc[common, factors] * 100.0
                res = newey_west_alpha(s.loc[common] * 100.0, fX, lags=12)
                row['Q5_Q1'] = res['alpha']
                row['Q5_Q1_t'] = res['t_alpha']
            out_rows.append(row)
        # T3-T1 of Q5-Q1
        if (1, 1) in pivot.columns and (3, 1) in pivot.columns:
            s = (pivot[(3, 5)] - pivot[(3, 1)]) - (pivot[(1, 5)] - pivot[(1, 1)])
            common = s.dropna().index.intersection(ff.index)
            fX = ff.loc[common, factors] * 100.0
            res = newey_west_alpha(s.loc[common] * 100.0, fX, lags=12)
            out_rows.append({'signal': sig_name, 'tercile': 'T3-T1',
                              'Q5_Q1': res['alpha'], 'Q5_Q1_t': res['t_alpha']})
    df = pd.DataFrame(out_rows)
    print(df.to_string(index=False, float_format='%.3f'))
    df.to_csv(f'{OUT}/table_07_double_lambda.csv', index=False)
    print(f"\nSaved {OUT}/table_07_double_lambda.csv")
    print('\nPaper Panel A cf : T1 Q5-Q1=0.51 (2.42), T3 Q5-Q1=1.02 (4.94), T3-T1=0.51 (3.18)')
    print('Paper Panel B dcf: T1 Q5-Q1=0.04 (0.47), T3 Q5-Q1=0.31 (3.93), T3-T1=0.27 (2.65)')
    print('Paper Panel C mom: T1 Q5-Q1=1.11 (3.28), T3 Q5-Q1=1.51 (4.79), T3-T1=0.41 (2.64)')


if __name__ == '__main__':
    main()
