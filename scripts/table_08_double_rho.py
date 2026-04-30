"""
Table VIII — Anomalies sorted by cash-flow persistence rho_f.

Same procedure as Table VII but using rho_f (cash-flow AR(1) persistence)
in place of lambda_f.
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


def main():
    panel = build_monthly_signals(start='1989-01-01', end='2016-12-31')
    panel = restrict_universe(panel, top_n=3000, min_prc=5.0)

    ibes = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['permno', 'anndats']].copy()
    ibes['permno'] = ibes['permno'].astype('int64')
    ibes = ibes.dropna(subset=['anndats']).sort_values('anndats')
    panel = panel.sort_values('date')
    panel = pd.merge_asof(
        panel, ibes, left_on='date', right_on='anndats', by='permno',
        direction='backward', tolerance=pd.Timedelta(days=730))
    panel = panel.dropna(subset=['anndats']).copy()

    fl = pd.read_parquet(f'{CACHE}/firm_lambda_rho.parquet')[['permno', 'rho_f']]
    fl['permno'] = fl['permno'].astype('int64')
    panel = panel.merge(fl, on='permno', how='left')
    print(f'Universe with rho_f: {len(panel.dropna(subset=["rho_f"])):,}')

    ff = pd.read_parquet(f'{CACHE}/ff_factors.parquet').copy()
    ff['date_m'] = ff['date'].dt.to_period('M')
    ff = ff.set_index('date_m')

    out_rows = []
    for sig_name, factors in [('cf', ['mktrf', 'smb', 'hml', 'umd']),
                               ('dcf', ['mktrf', 'smb', 'hml', 'umd']),
                               ('mom', ['mktrf', 'smb', 'hml'])]:
        p = panel[(panel['date'] >= '1990-01-01') & (panel['date'] <= '2015-12-31')].copy()
        p = p.dropna(subset=[sig_name, 'ret', 'rho_f'])
        p['T'] = p.groupby('date_m')['rho_f'].transform(
            lambda s: pd.qcut(s, 3, labels=False, duplicates='drop') + 1)
        p['Q'] = p.groupby(['date_m', 'T'])[sig_name].transform(
            lambda s: pd.qcut(s, 5, labels=False, duplicates='drop') + 1)
        g = p.groupby(['date_m', 'T', 'Q'])['ret'].mean().reset_index()
        pivot = g.pivot_table(index='date_m', columns=['T', 'Q'], values='ret')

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
            if (T, 1) in pivot.columns and (T, 5) in pivot.columns:
                s = pivot[(T, 5)] - pivot[(T, 1)]
                common = s.dropna().index.intersection(ff.index)
                fX = ff.loc[common, factors] * 100.0
                res = newey_west_alpha(s.loc[common] * 100.0, fX, lags=12)
                row['Q5_Q1'] = res['alpha']
                row['Q5_Q1_t'] = res['t_alpha']
            out_rows.append(row)
        if (1, 1) in pivot.columns and (3, 1) in pivot.columns:
            s = (pivot[(3, 5)] - pivot[(3, 1)]) - (pivot[(1, 5)] - pivot[(1, 1)])
            common = s.dropna().index.intersection(ff.index)
            fX = ff.loc[common, factors] * 100.0
            res = newey_west_alpha(s.loc[common] * 100.0, fX, lags=12)
            out_rows.append({'signal': sig_name, 'tercile': 'T3-T1',
                              'Q5_Q1': res['alpha'], 'Q5_Q1_t': res['t_alpha']})
    df = pd.DataFrame(out_rows)
    print(df.to_string(index=False, float_format='%.3f'))
    df.to_csv(f'{OUT}/table_08_double_rho.csv', index=False)
    print(f"\nSaved {OUT}/table_08_double_rho.csv")
    print('\nPaper Panel A cf : T1 Q5-Q1=0.64 (3.48), T3 Q5-Q1=0.91 (4.27), T3-T1=0.27 (2.18)')
    print('Paper Panel B dcf: T1 Q5-Q1=-0.06 (-0.61), T3 Q5-Q1=0.37 (3.71), T3-T1=0.43 (3.49)')
    print('Paper Panel C mom: T1 Q5-Q1=1.03 (3.39), T3 Q5-Q1=1.37 (3.76), T3-T1=0.34 (2.08)')


if __name__ == '__main__':
    main()
