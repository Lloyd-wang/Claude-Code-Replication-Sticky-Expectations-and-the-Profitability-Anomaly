"""
Table II — Profitability and Momentum in the I/B/E/S sample.

We sort stocks each month into quintiles of cf, dcf, or mom, on the universe of
top-3000 NYSE/Amex/Nasdaq common stocks with prc_lag1 > $5 (1990-2013).
Equally-weighted portfolio returns are reported as

  Panel A : excess returns (ret - rf, in %)
  Panel B : CAPM alpha (vs MKTRF)
  Panel C : Fama-French (1993) three-factor alpha (MKTRF SMB HML)
  Panel D : Carhart (1997) four-factor alpha (MKTRF SMB HML UMD)

Standard errors use Newey-West with 12 lags.
"""
import os
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _returns_helpers import (
    build_monthly_signals, restrict_universe, quintile_long_short_returns,
    newey_west_alpha,
)

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


def alpha_table(returns_q, factors, models):
    """For each of Q1..Q5,Q5_Q1, compute the alpha and t-stat under each model."""
    rows = []
    for q in returns_q.columns:
        s = returns_q[q]
        for name, X in models.items():
            if X is None:
                Xq = None
                rhs = s.dropna() * 100.0  # store percent for excess
                if name == 'Excess':
                    rhs = rhs - factors.loc[rhs.index, 'rf'] * 100.0
                res = newey_west_alpha(rhs, None, lags=12)
            else:
                merged = pd.concat([s, factors[X]], axis=1).dropna()
                y = (merged.iloc[:, 0] - factors.loc[merged.index, 'rf']) * 100.0
                if q == 'Q5_Q1':
                    y = merged.iloc[:, 0] * 100.0  # long-short, no rf adj
                Xv = merged[X] * 100.0
                res = newey_west_alpha(y, Xv, lags=12)
            rows.append({'panel': name, 'quintile': q, 'alpha': res['alpha'],
                         't': res['t_alpha'], 'n': res['n']})
    return pd.DataFrame(rows)


def main():
    panel = build_monthly_signals(start='1989-01-01', end='2014-12-31')
    panel = restrict_universe(panel, top_n=3000, min_prc=5.0)
    print(f'Universe rows (full): {len(panel):,}')

    # Restrict to firms with IBES coverage and active analyst forecast at month
    ibes_link = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['permno', 'PENDS', 'anndats']].copy()
    ibes_link['permno'] = ibes_link['permno'].astype('int64')
    ibes_link = ibes_link.rename(columns={'anndats': 'ann_date'})
    ibes_link = ibes_link.dropna(subset=['ann_date']).sort_values('ann_date')
    panel = panel.sort_values('date')
    panel = pd.merge_asof(
        panel, ibes_link[['permno', 'ann_date']],
        left_on='date', right_on='ann_date', by='permno',
        direction='backward', tolerance=pd.Timedelta(days=730))
    panel = panel.dropna(subset=['ann_date']).copy()
    print(f'Universe rows (IBES sample, active coverage): {len(panel):,}')

    # FF factors (monthly)
    ff = pd.read_parquet(f'{CACHE}/ff_factors.parquet').copy()
    ff['date_m'] = ff['date'].dt.to_period('M')
    ff = ff.set_index('date_m')

    out_rows = []
    for sig_name in ['cf', 'dcf', 'mom']:
        rets = quintile_long_short_returns(panel, sig_name,
                                            period_start='1990-01-01',
                                            period_end='2013-12-31')
        # rets index is already date_m
        # Align with factors
        common = rets.index.intersection(ff.index)
        rets = rets.loc[common]
        ffm = ff.loc[common]
        for q in rets.columns:
            r = rets[q] * 100.0  # percent
            # Excess returns: subtract rf except for long-short (already a spread)
            if q == 'Q5_Q1':
                r_ex = r
            else:
                r_ex = r - ffm['rf'] * 100.0

            row = {'signal': sig_name, 'quintile': q}

            # Panel A: excess returns
            res = newey_west_alpha(r_ex, None, lags=12)
            row['excess'] = res['alpha']; row['t_excess'] = res['t_alpha']

            # Panel B: CAPM
            X = ffm[['mktrf']] * 100.0
            res = newey_west_alpha(r_ex, X, lags=12)
            row['capm'] = res['alpha']; row['t_capm'] = res['t_alpha']

            # Panel C: FF3
            X = ffm[['mktrf', 'smb', 'hml']] * 100.0
            res = newey_west_alpha(r_ex, X, lags=12)
            row['ff3'] = res['alpha']; row['t_ff3'] = res['t_alpha']

            # Panel D: Carhart (skip mom row)
            if sig_name != 'mom':
                X = ffm[['mktrf', 'smb', 'hml', 'umd']] * 100.0
                res = newey_west_alpha(r_ex, X, lags=12)
                row['carhart'] = res['alpha']; row['t_carhart'] = res['t_alpha']
            else:
                row['carhart'] = np.nan; row['t_carhart'] = np.nan
            out_rows.append(row)

    df = pd.DataFrame(out_rows)
    print(df.to_string(index=False, float_format='%.3f'))
    df.to_csv(f'{OUT}/table_02_anomalies.csv', index=False)
    print(f"\nSaved {OUT}/table_02_anomalies.csv")

    # Pretty layout matching Table II structure
    pretty = pd.DataFrame()
    for sig_name in ['cf', 'dcf', 'mom']:
        sub = df[df['signal'] == sig_name].set_index('quintile')
        for panel_name, col in [('A_excess', 'excess'), ('B_capm', 'capm'),
                                 ('C_ff3', 'ff3'), ('D_carhart', 'carhart')]:
            row = {'panel': panel_name, 'signal': sig_name}
            for q in ['Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q5_Q1']:
                row[q] = sub.loc[q, col] if q in sub.index else np.nan
                row[q + '_t'] = sub.loc[q, 't_' + col] if q in sub.index else np.nan
            pretty = pd.concat([pretty, pd.DataFrame([row])], ignore_index=True)
    pretty.to_csv(f'{OUT}/table_02_anomalies_pretty.csv', index=False)

    # Comparison vs paper Table II
    print("\nPAPER:  cf Q5-Q1 Excess=0.56 (t=2.33), CAPM=0.72 (3.14), FF3=0.66 (3.23), Carhart=0.70 (3.56)")
    print("PAPER: dcf Q5-Q1 Excess=0.20 (t=2.83), CAPM=0.21 (2.94), FF3=0.21 (3.04), Carhart=0.18 (2.87)")
    print("PAPER: mom Q5-Q1 Excess=1.01 (2.89), CAPM=1.10 (3.48), FF3=1.23 (3.68)")


if __name__ == '__main__':
    main()
