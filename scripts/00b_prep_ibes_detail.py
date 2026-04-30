"""
Build the IBES analyst-level detail panel and the median-consensus firm panel.

Inputs:
  data/IBES detail history.dta — per-analyst EPS forecasts (~25.6M rows)
  data/EPS_unadj_act.dta        — annual EPS actuals + announcement dates

Outputs (cache/):
  ibes_detail.parquet     — analyst-level forecasts (TICKER,ANALYS,ANNDATS,FPEDATS,VALUE,FPI)
  detail_panel.parquet    — firm-FYE panel with detail-based consensus
                            (F1, F2, F3) computed as the MEDIAN forecast over
                            the 45-day window after each prior announcement.
                            Each analyst contributes only the FIRST forecast in
                            the window (per paper).

Sample restrictions:
  USFIRM==1, MEASURE==EPS, FPI in {1,2,3}, VALUE non-missing.
"""
import os
import time
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
DATA = f'{ROOT}/data'
CACHE = f'{ROOT}/cache'
os.makedirs(CACHE, exist_ok=True)


def load_detail():
    print('Reading IBES detail history...')
    t = time.time()
    cols = ['TICKER', 'ANALYS', 'ESTIMATOR', 'FPI', 'MEASURE', 'VALUE',
            'USFIRM', 'FPEDATS', 'ANNDATS']
    fc = pd.read_stata(f'{DATA}/IBES detail history.dta', columns=cols)
    print(f'  raw rows: {len(fc):,}  ({time.time()-t:.1f}s)')
    fc = fc[(fc['USFIRM'] == 1) & (fc['MEASURE'] == 'EPS')]
    fc = fc[fc['FPI'].astype(str).isin(['1', '2', '3'])]
    fc = fc.dropna(subset=['VALUE', 'ANNDATS', 'FPEDATS'])
    fc = fc[['TICKER', 'ANALYS', 'ESTIMATOR', 'FPI', 'VALUE', 'FPEDATS', 'ANNDATS']]
    fc['ANALYS'] = fc['ANALYS'].astype('Int64')
    print(f'  filtered: {len(fc):,}  ({time.time()-t:.1f}s)')
    return fc


def load_actuals():
    print('Reading actuals...')
    a = pd.read_stata(f'{DATA}/EPS_unadj_act.dta')
    a = a[(a['MEASURE'] == 'EPS') & (a['PDICITY'] == 'ANN') & (a['USFIRM'] == 1)]
    a = a[['TICKER', 'PENDS', 'ANNDATS', 'VALUE']].dropna(
        subset=['VALUE', 'ANNDATS', 'PENDS'])
    a = a.rename(columns={'VALUE': 'eps_actual', 'ANNDATS': 'anndats'})
    a = a.sort_values(['TICKER', 'PENDS', 'anndats']).drop_duplicates(
        ['TICKER', 'PENDS'], keep='first')
    a['fyear'] = a['PENDS'].dt.year
    return a


def build_consensus(detail, actuals):
    """For each (TICKER, FPEDATS) and each h in {1,2,3}, compute the median
    detail forecast issued in the 45 days after the FY t-h announcement.

    Detail forecasts must be matched to FPEDATS; only the FIRST forecast per
    (analyst, TICKER, FPEDATS) within the 45-day window is kept (paper rule).
    """
    print('Building actuals lag info...')
    a = actuals.sort_values(['TICKER', 'PENDS']).copy()
    a['anndats_lag1'] = a.groupby('TICKER')['anndats'].shift(1)
    a['anndats_lag2'] = a.groupby('TICKER')['anndats'].shift(2)
    a['anndats_lag3'] = a.groupby('TICKER')['anndats'].shift(3)

    # detail panel keyed by (TICKER, FPEDATS); ANNDATS is the announce date of
    # the analyst's forecast (date issued).
    d = detail.copy()
    d = d.sort_values(['TICKER', 'FPEDATS', 'ANNDATS'])

    # Build, per (TICKER, FPEDATS) and per analyst, the FIRST forecast issued in
    # each of the three windows.

    def compute_F_h(window_col_name, out_name):
        """For each row in `a`, find the median across analysts of the FIRST
        forecast each analyst issued within [anndats_{t-h}, anndats_{t-h}+45d]
        for FPEDATS = PENDS_t."""
        L = a.dropna(subset=[window_col_name]).copy()
        L = L.rename(columns={'PENDS': 'FPEDATS'})
        L['win_start'] = L[window_col_name]
        L['win_end']   = L[window_col_name] + pd.Timedelta(days=45)

        # join detail to lookup window. Use sort + groupby for memory efficiency.
        # Strategy: limit detail to FPI in {1,2,3} regardless of FPI (don't filter
        # by FPI value; rely on the 45-day window).
        # First merge detail with L on (TICKER, FPEDATS) so we know the window.
        Ls = L[['TICKER', 'FPEDATS', 'win_start', 'win_end',
                'eps_actual', 'fyear']].copy()
        sub = d.merge(Ls, on=['TICKER', 'FPEDATS'], how='inner')
        sub = sub[(sub['ANNDATS'] >= sub['win_start']) &
                  (sub['ANNDATS'] <= sub['win_end'])]
        # Each analyst contributes only the first forecast in the window
        sub = sub.sort_values(['TICKER', 'FPEDATS', 'ANALYS', 'ANNDATS'])
        sub = sub.drop_duplicates(['TICKER', 'FPEDATS', 'ANALYS'], keep='first')

        # Median consensus per (TICKER, FPEDATS)
        cons = (sub.groupby(['TICKER', 'FPEDATS'])
                   .agg(med=('VALUE', 'median'),
                        nanal=('ANALYS', 'nunique'))
                   .reset_index())
        cons = cons.rename(columns={'med': out_name, 'nanal': out_name + '_n'})

        # Also keep analyst-level forecasts for further analysis. We'll save the
        # filtered `sub` for h=1 only (used for analyst-level lambda_a).
        if out_name == 'F1':
            sub2 = sub[['TICKER', 'FPEDATS', 'ANALYS', 'ESTIMATOR', 'VALUE',
                        'ANNDATS', 'eps_actual', 'fyear']].copy()
            sub2.to_parquet(f'{CACHE}/ibes_detail_F1_window.parquet')
            print(f"  saved analyst-level F1 records: {len(sub2):,}")

        return cons

    print('Computing F1 (consensus 45d after FY t-1 announcement)...')
    F1 = compute_F_h('anndats_lag1', 'F1')
    print(f"  F1: {len(F1):,}")
    print('Computing F2...')
    F2 = compute_F_h('anndats_lag2', 'F2')
    print(f"  F2: {len(F2):,}")
    print('Computing F3...')
    F3 = compute_F_h('anndats_lag3', 'F3')
    print(f"  F3: {len(F3):,}")

    # Merge to firm-FYE
    print('Merging consensus into firm panel...')
    a2 = a.rename(columns={'PENDS': 'FPEDATS'}).copy()
    a2['eps_lag1'] = a2.groupby('TICKER')['eps_actual'].shift(1)
    a2['eps_lag2'] = a2.groupby('TICKER')['eps_actual'].shift(2)
    a2['eps_lag3'] = a2.groupby('TICKER')['eps_actual'].shift(3)
    a2['pends_lag1'] = a2.groupby('TICKER')['FPEDATS'].shift(1)
    a2['pends_lag2'] = a2.groupby('TICKER')['FPEDATS'].shift(2)
    a2['pends_lag3'] = a2.groupby('TICKER')['FPEDATS'].shift(3)
    a2 = a2.rename(columns={'FPEDATS': 'PENDS'})

    panel = a2.merge(F1.rename(columns={'FPEDATS':'PENDS'}), on=['TICKER','PENDS'], how='left')
    panel = panel.merge(F2.rename(columns={'FPEDATS':'PENDS'}), on=['TICKER','PENDS'], how='left')
    panel = panel.merge(F3.rename(columns={'FPEDATS':'PENDS'}), on=['TICKER','PENDS'], how='left')
    print(f'Firm-FYE panel: {len(panel):,}')
    print(f'Non-null: F1={panel["F1"].notna().sum()} F2={panel["F2"].notna().sum()} F3={panel["F3"].notna().sum()}')
    return panel


if __name__ == '__main__':
    detail = load_detail()
    actuals = load_actuals()
    panel = build_consensus(detail, actuals)
    panel.to_parquet(f'{CACHE}/detail_panel.parquet')
    print(f'Saved {CACHE}/detail_panel.parquet')

    # Also save a thin detail file for analyst-level work
    detail_thin = detail[['TICKER', 'ANALYS', 'ESTIMATOR', 'FPI', 'VALUE',
                           'FPEDATS', 'ANNDATS']].copy()
    detail_thin.to_parquet(f'{CACHE}/ibes_detail.parquet')
    print(f'Saved {CACHE}/ibes_detail.parquet')
