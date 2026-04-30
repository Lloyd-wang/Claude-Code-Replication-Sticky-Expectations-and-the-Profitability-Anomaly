"""
Figure 2 — Forecast error as a function of past cash flows.

Sort observations into 20 equally-populated bins of cf_{f,t-1}; for each bin
plot mean cf and mean forecast error (pi_{f,t} - F_{t-1} pi_{f,t})/P_{f,t-2}.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


def main():
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()
    # Use cf_lag1 (cf at t-1, i.e. previous fiscal year-end cash flow)
    df = m[['cf_lag1', 'fe1']].dropna().replace([np.inf, -np.inf], np.nan).dropna()
    print(f'rows: {len(df):,}')
    df['bin'] = pd.qcut(df['cf_lag1'], 20, labels=False, duplicates='drop')
    g = df.groupby('bin').agg(cf=('cf_lag1', 'mean'), fe=('fe1', 'mean'),
                                n=('cf_lag1', 'size'))
    print(g)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(g['cf'], g['fe'], color='black')
    ax.axhline(0, color='gray', lw=0.5)
    ax.set_xlabel('Cash Flow (cf_{t-1} = oancf/at)')
    ax.set_ylabel('Forecast Error  (π − F_{t-1}π) / P_{t-2}')
    ax.set_title('Figure 2: Forecast error and cash flows')
    plt.tight_layout()
    plt.savefig(f'{OUT}/figure_02_fe_cf.png', dpi=150)
    g.to_csv(f'{OUT}/figure_02_fe_cf.csv')
    print(f"Saved {OUT}/figure_02_fe_cf.png and .csv")


if __name__ == '__main__':
    main()
