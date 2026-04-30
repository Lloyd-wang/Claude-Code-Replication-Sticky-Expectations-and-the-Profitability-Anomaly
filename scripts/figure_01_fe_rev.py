"""
Figure 1 — Forecast errors as a function of forecast revisions.

Sort observations into 20 equally-populated bins of (F_{t-1} pi_{f,t}
- F_{t-2} pi_{f,t}) / P_{f,t-2}; for each bin compute the mean forecast error
(pi_{f,t} - F_{t-1} pi_{f,t}) / P_{f,t-2} and the mean forecast revision.
Plot mean forecast error vs mean revision.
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
    df = m[['rev1', 'fe1']].dropna().replace([np.inf, -np.inf], np.nan).dropna()
    print(f'rows: {len(df):,}')

    df['bin'] = pd.qcut(df['rev1'], 20, labels=False, duplicates='drop')
    g = df.groupby('bin').agg(rev=('rev1', 'mean'), fe=('fe1', 'mean'),
                                n=('rev1', 'size'))
    print(g)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(g['rev'], g['fe'], color='black')
    ax.axhline(0, color='gray', lw=0.5)
    ax.axvline(0, color='gray', lw=0.5)
    ax.set_xlabel('Revision  (F_{t-1}π − F_{t-2}π) / P_{t-2}')
    ax.set_ylabel('Forecast Error  (π − F_{t-1}π) / P_{t-2}')
    ax.set_title('Figure 1: Forecast errors and forecast revisions')
    ax.set_xlim(-0.10, 0.05)
    plt.tight_layout()
    plt.savefig(f'{OUT}/figure_01_fe_rev.png', dpi=150)
    g.to_csv(f'{OUT}/figure_01_fe_rev.csv')
    print(f"Saved {OUT}/figure_01_fe_rev.png and .csv")


if __name__ == '__main__':
    main()
