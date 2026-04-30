"""
Build the master firm-fiscal-year panel using DETAIL-based consensus.

Identical pipeline to 02_build_master.py but the consensus forecasts F1, F2,
F3 are computed in 00b_prep_ibes_detail.py from the IBES detail file as the
median over the 45-day window — exactly the methodology described in the
paper. This replaces the previous master.parquet built from the summary file.

Output: cache/master.parquet
"""
import os
import time
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'

t0 = time.time()
print('Loading...')
panel = pd.read_parquet(f'{CACHE}/detail_panel.parquet')
ic = pd.read_stata(f'{ROOT}/data/iclink_updated.dta')
ic.columns = [c.lower() for c in ic.columns]
ic = ic.dropna(subset=['permno'])
ic = ic[ic['score'] <= 2]
ic['permno'] = ic['permno'].astype(int)

# 1. Link IBES TICKER -> CRSP PERMNO
panel = panel.rename(columns={'TICKER': 'ticker'})
m = panel.merge(ic[['ticker', 'permno', 'sdate', 'edate']], on='ticker', how='left')
valid = (m['PENDS'] >= m['sdate']) & (m['PENDS'] <= m['edate'])
m = m[valid | m['permno'].isna()].dropna(subset=['permno'])
m = m.sort_values(['ticker', 'PENDS', 'permno']).drop_duplicates(['ticker', 'PENDS'], keep='first')
m['permno'] = m['permno'].astype(int)
print(f'Linked: {len(m):,} rows')

# 2. CRSP prices and cfacshr
msf = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')
msf['date_m'] = msf['date'].dt.to_period('M')
msf['absprc'] = msf['prc'].abs()

m = m.sort_values(['permno', 'PENDS']).copy()

def add_prc_cfac(df, date_col, suf):
    df = df.copy()
    df[f'period_{suf}'] = pd.to_datetime(df[date_col]).dt.to_period('M')
    sub = msf[['permno', 'date_m', 'absprc', 'cfacshr']].rename(
        columns={'date_m': f'period_{suf}', 'absprc': f'prc_{suf}',
                 'cfacshr': f'cfacshr_{suf}'})
    return df.merge(sub, on=['permno', f'period_{suf}'], how='left')

for col, suf in [('PENDS','t'), ('pends_lag1','lag1'),
                 ('pends_lag2','lag2'), ('pends_lag3','lag3')]:
    m = add_prc_cfac(m, col, suf)

# Anndats cfac
m['period_anndats_t'] = pd.to_datetime(m['anndats']).dt.to_period('M')
sub = msf[['permno', 'date_m', 'cfacshr']].rename(columns={'date_m':'period_anndats_t', 'cfacshr':'cfacshr_anndats_t'})
m = m.merge(sub, on=['permno', 'period_anndats_t'], how='left')

# Forecast cfac: detail-based consensus statpers is anndats_lag{h-1}+offset.
# We'll approximate the forecast formation date as the prior announcement date,
# i.e. anndats_lag1 for F1, etc. Use the cfacshr at that date as the "statpers"
# adjustment factor.
for fhx, lagcol in [('F1','pends_lag1'), ('F2','pends_lag2'), ('F3','pends_lag3')]:
    m[f'{fhx}_period'] = pd.to_datetime(m[lagcol]).dt.to_period('M') + 2  # ~2m after FYE_lag
    sub = msf[['permno', 'date_m', 'cfacshr']].rename(columns={'date_m': f'{fhx}_period', 'cfacshr': f'cfacshr_{fhx}'})
    m = m.merge(sub, on=['permno', f'{fhx}_period'], how='left')

# Ensure floats
for c in ['eps_actual','eps_lag1','eps_lag2','eps_lag3','prc_t','prc_lag1','prc_lag2','prc_lag3',
          'F1','F2','F3','cfacshr_anndats_t','cfacshr_F1','cfacshr_F2','cfacshr_F3']:
    m[c] = pd.to_numeric(m[c], errors='coerce').astype('float64')

def adj(v_col, c_col):
    v = m[v_col].values
    a = m['cfacshr_anndats_t'].values
    c = m[c_col].values
    return np.where((c > 0) & np.isfinite(c), v * a / c, np.nan)

m['F1a'] = adj('F1', 'cfacshr_F1')
m['F2a'] = adj('F2', 'cfacshr_F2')
m['F3a'] = adj('F3', 'cfacshr_F3')

# 3. Build derived variables
m['fe1']   = (m['eps_actual'] - m['F1a']) / m['prc_lag2']
m['fe2']   = (m['eps_actual'] - m['F2a']) / m['prc_lag2']
m['rev1']  = (m['F1a'] - m['F2a']) / m['prc_lag2']
m['rev2']  = (m['F2a'] - m['F3a']) / m['prc_lag3']
m['rev1_p3'] = (m['F1a'] - m['F2a']) / m['prc_lag3']
m['trend'] = (m['eps_lag1'] - m['eps_lag2']) / m['prc_lag2']
m['F1_p2'] = m['F1a'] / m['prc_lag2']
m['F2_p2'] = m['F2a'] / m['prc_lag2']
m['F2_p3'] = m['F2a'] / m['prc_lag3']
m['F3_p3'] = m['F3a'] / m['prc_lag3']
m['pi_p2'] = m['eps_actual'] / m['prc_lag2']

# 4. Compustat funda
ccm = pd.read_parquet(f'{CACHE}/ccm_link.parquet').dropna(subset=['gvkey']).copy()
ccm['linkenddt'] = ccm['linkenddt'].fillna(pd.Timestamp('2099-12-31'))
funda = pd.read_parquet(f'{CACHE}/comp_funda.parquet')
funda = funda.sort_values(['gvkey', 'datadate']).copy()
funda['cf'] = funda['oancf'] / funda['at']
funda['cf_lag1'] = funda.groupby('gvkey')['cf'].shift(1)
funda['cf_lag2'] = funda.groupby('gvkey')['cf'].shift(2)
funda['cf_lag3'] = funda.groupby('gvkey')['cf'].shift(3)

m_pg = m.merge(ccm[['permno','gvkey','linkdt','linkenddt']], on='permno', how='left')
m_pg = m_pg[((m_pg['PENDS'] >= m_pg['linkdt']) & (m_pg['PENDS'] <= m_pg['linkenddt'])) | m_pg['gvkey'].isna()]
m_pg = m_pg.drop_duplicates(['permno','PENDS'], keep='first')

m_pg['PENDS'] = pd.to_datetime(m_pg['PENDS'])
m_pg = m_pg.sort_values('PENDS')
funda_s = funda.sort_values('datadate')
linked = pd.merge_asof(
    m_pg.dropna(subset=['gvkey']),
    funda_s,
    left_on='PENDS', right_on='datadate',
    by='gvkey', direction='nearest', tolerance=pd.Timedelta(days=15),
)
nogv = m_pg[m_pg['gvkey'].isna()].copy()
master = pd.concat([linked, nogv], ignore_index=True, sort=False)

keep_cols = ['permno','gvkey','ticker','PENDS','anndats','fyear','eps_actual',
             'eps_lag1','eps_lag2','eps_lag3','pends_lag1','pends_lag2','pends_lag3',
             'F1a','F2a','F3a','fe1','fe2','rev1','rev2','rev1_p3','trend',
             'F1_p2','F2_p2','F2_p3','F3_p3','pi_p2',
             'prc_t','prc_lag1','prc_lag2','prc_lag3',
             'cf','cf_lag1','cf_lag2','cf_lag3','oancf','at','datadate',
             'F1_n','F2_n','F3_n']
keep_cols = [c for c in keep_cols if c in master.columns]
master = master[keep_cols].copy()
master = master.sort_values(['permno','PENDS']).drop_duplicates(['permno','PENDS'])

# Force plain float64
for c in ['cf','cf_lag1','cf_lag2','cf_lag3','oancf','at']:
    if c in master.columns:
        master[c] = pd.to_numeric(master[c], errors='coerce').astype('float64')

# Δcf
master['dcf'] = master['cf'] - master['cf_lag1']

# 5. Trim 5xIQR
def trim_5iqr(df, cols):
    out = df.copy()
    for c in cols:
        if c not in out.columns: continue
        s = pd.Series(pd.to_numeric(out[c], errors='coerce'), dtype='float64')
        s = s.replace([np.inf,-np.inf], np.nan)
        if s.notna().sum() < 10:
            out[c] = s.values; continue
        q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
        lo, hi = med - 5 * iqr, med + 5 * iqr
        s.loc[(s < lo) | (s > hi)] = np.nan
        out[c] = s.values
    return out

trim_cols = ['fe1','fe2','rev1','rev2','rev1_p3','trend',
             'F1_p2','F2_p2','F2_p3','F3_p3','pi_p2','cf','dcf']
master = trim_5iqr(master, trim_cols)

# Also save an UN-TRIMMED variant of fe1/rev1 in master for per-firm lambda_f
# estimation (where 5xIQR observation trim attenuates the slope).
master['fe1_raw'] = (master['eps_actual'] - master['F1a']) / master['prc_lag2']
master['rev1_raw'] = (master['F1a'] - master['F2a']) / master['prc_lag2']
# Replace inf with NaN, but no IQR trim here
master['fe1_raw'] = pd.to_numeric(master['fe1_raw'], errors='coerce').replace([np.inf,-np.inf], np.nan)
master['rev1_raw'] = pd.to_numeric(master['rev1_raw'], errors='coerce').replace([np.inf,-np.inf], np.nan)
print(f'Master rows: {len(master):,}')
master.to_parquet(f'{CACHE}/master.parquet')
print(f'Saved {CACHE}/master.parquet')
print(f'Took {time.time()-t0:.1f}s')
