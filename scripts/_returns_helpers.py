"""
Helpers used by the portfolio-sort tables.

Builds a monthly stock-level panel of (permno, month) returns with the active
profitability/momentum signals attached. Signals follow the paper:
  cf  : oancf/at, set to value after fiscal-year earnings announcement (rdq);
        valid until next FYE announcement.
  dcf : cf - cf_lag1 (year-over-year change), updated on same schedule.
  mom : cumulative ret over months t-12 .. t-2.

Sample restrictions:
  share codes 10 or 11 (US common stock)
  exchange codes 1, 2, or 3 (NYSE / Amex / Nasdaq)
  prior-month price >= $5 (penny-stock filter)
  among the 3000 largest stocks by previous-June market cap
  sample period 1990-2013 (per paper Table II) or 1990-2015 (Table VII/VIII)

Returns:
  monthly_panel(): DataFrame keyed by (permno, month) with columns:
        ret, exret, cf, dcf, mom, lambda_f, rho_f, mktcap, prc_lag1
"""
import os
import numpy as np
import pandas as pd

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'


def build_monthly_signals(start='1985-01-01', end='2018-12-31'):
    msf   = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')
    funda = pd.read_parquet(f'{CACHE}/comp_funda.parquet')
    fundq = pd.read_parquet(f'{CACHE}/comp_fundq_rdq.parquet')
    ccm   = pd.read_parquet(f'{CACHE}/ccm_link.parquet')
    msf   = msf[(msf['date'] >= start) & (msf['date'] <= end)].copy()
    msf['absprc'] = msf['prc'].abs()

    # ---- 1. Sample filters: share code & exchange ----
    msf = msf[msf['shrcd'].isin([10.0, 11.0]) & msf['exchcd'].isin([1.0, 2.0, 3.0])].copy()

    # ---- 2. Build firm-FY signals: cf, dcf, plus the rdq used to time updates
    funda = funda.sort_values(['gvkey', 'datadate']).copy()
    funda['cf'] = funda['oancf'] / funda['at']
    funda['cf_lag1'] = funda.groupby('gvkey')['cf'].shift(1)
    funda['dcf'] = funda['cf'] - funda['cf_lag1']
    # match RDQ from fundq (annual = fqtr where datadate matches funda's datadate)
    fundq2 = fundq.dropna(subset=['rdq']).copy()
    funda = funda.merge(fundq2[['gvkey', 'datadate', 'rdq']],
                        on=['gvkey', 'datadate'], how='left')
    # If rdq missing, fall back to datadate + 90 days
    funda['anndate'] = funda['rdq'].fillna(funda['datadate'] + pd.Timedelta(days=90))
    # Per paper: signal applies "in the month following" the announcement.
    # Shift the activation date to first day of month after anndate so it does
    # not show up in the same calendar month as the rdq.
    funda['anndate_active'] = (funda['anndate'] + pd.offsets.MonthBegin(1)).dt.normalize()
    # Trim signals 5x IQR
    for c in ['cf', 'dcf']:
        s = pd.to_numeric(funda[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
        s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
        funda[c] = s.values

    # ---- 3. Map gvkey -> permno via ccm link ----
    ccm = ccm.dropna(subset=['gvkey']).copy()
    ccm['linkenddt'] = ccm['linkenddt'].fillna(pd.Timestamp('2099-12-31'))
    funda_p = funda.merge(ccm[['gvkey', 'permno', 'linkdt', 'linkenddt']],
                          on='gvkey', how='inner')
    valid = (funda_p['anndate'] >= funda_p['linkdt']) & (funda_p['anndate'] <= funda_p['linkenddt'])
    funda_p = funda_p[valid].copy()

    # ---- 4. For each (permno, month), assign latest cf/dcf where anndate <= month_start
    # Build firm-level signal panel: (permno, anndate) -> (cf, dcf). Sort and use
    # merge_asof on month-end against month_start of each msf row.
    sig = funda_p[['permno', 'anndate_active', 'cf', 'dcf']].dropna(subset=['permno', 'anndate_active']).copy()
    sig['permno'] = sig['permno'].astype('int64')
    sig = sig.sort_values('anndate_active')
    msf['permno'] = msf['permno'].astype('int64')
    msf = msf.sort_values('date')
    msf['month_end'] = msf['date']
    panel = pd.merge_asof(
        msf, sig, left_on='date', right_on='anndate_active', by='permno',
        direction='backward', tolerance=pd.Timedelta(days=400),
    )
    # Note: paper says signal is valid until NEXT announcement, so 365 + slack.

    # ---- 5. Build mom signal: cumret over months [t-12, t-2]. Using log-returns sum
    panel['lr'] = np.log1p(pd.to_numeric(panel['ret'], errors='coerce'))
    panel = panel.sort_values(['permno', 'date'])
    panel['lr_l'] = panel.groupby('permno')['lr'].shift(2)
    # Sum log-rets from lag2..lag12 (11 months). Use rolling.
    panel['mom_sum'] = panel.groupby('permno')['lr_l'].transform(
        lambda s: s.rolling(window=11, min_periods=8).sum())
    panel['mom'] = np.expm1(panel['mom_sum'])

    # ---- 6. Penny stock filter: prior month abs price > 5
    panel['prc_lag1'] = panel.groupby('permno')['absprc'].shift(1)

    # ---- 7. Market cap (in million $) using shrout * prc, and June lag for size rank
    panel['mktcap'] = panel['absprc'] * panel['shrout'] / 1000.0  # in millions
    panel['date_m'] = panel['date'].dt.to_period('M')

    # June market cap for size rank (used to keep top-3000 stocks)
    june_mc = panel[panel['date'].dt.month == 6][['permno', 'date', 'mktcap']].copy()
    june_mc['year'] = june_mc['date'].dt.year
    june_mc = june_mc.rename(columns={'mktcap': 'mktcap_june'})
    panel['rank_year'] = np.where(panel['date'].dt.month >= 7,
                                  panel['date'].dt.year,
                                  panel['date'].dt.year - 1)
    panel = panel.merge(june_mc[['permno', 'year', 'mktcap_june']],
                        left_on=['permno', 'rank_year'],
                        right_on=['permno', 'year'], how='left')

    return panel


def restrict_universe(panel, top_n=3000, min_prc=5.0):
    """Apply paper's portfolio universe: top 3000 by June mktcap and prc_lag1>$5."""
    pp = panel[panel['prc_lag1'] > min_prc].copy()
    # Top-3000 by previous June market cap each month
    pp = pp.dropna(subset=['mktcap_june'])
    pp['rank_size'] = pp.groupby('date_m')['mktcap_june'].rank(method='first', ascending=False)
    pp = pp[pp['rank_size'] <= top_n].copy()
    return pp


def quintile_long_short_returns(panel, signal, period_start='1990-01-01',
                                 period_end='2013-12-31', weight='ew',
                                 breakpoints='nyse'):
    """For each month, sort stocks into 5 portfolios by `signal` and return
    monthly equal-weighted average returns of each portfolio plus Q5-Q1.

    breakpoints='nyse' uses NYSE-only stocks to set quintile cutoffs (paper's
    convention). 'all' uses the full universe.
    """
    p = panel[(panel['date'] >= period_start) & (panel['date'] <= period_end)].copy()
    p = p.dropna(subset=[signal, 'ret'])
    if breakpoints == 'nyse' and 'exchcd' in p.columns:
        nyse = p[p['exchcd'] == 1.0]
        bp = (nyse.groupby('date_m')[signal]
                  .quantile([0.2, 0.4, 0.6, 0.8])
                  .unstack())
        bp.columns = ['b1', 'b2', 'b3', 'b4']
        p = p.merge(bp.reset_index(), on='date_m', how='left')
        sig = p[signal].astype(float).values
        b1 = p['b1'].values; b2 = p['b2'].values; b3 = p['b3'].values; b4 = p['b4'].values
        q = np.full(len(p), np.nan)
        valid = (~np.isnan(sig)) & (~np.isnan(b1))
        q = np.where(valid & (sig <  b1), 1,
            np.where(valid & (sig <  b2), 2,
            np.where(valid & (sig <  b3), 3,
            np.where(valid & (sig <  b4), 4,
            np.where(valid, 5, np.nan)))))
        p['q'] = q
    else:
        p['q'] = p.groupby('date_m')[signal].transform(
            lambda s: pd.qcut(s, 5, labels=False, duplicates='drop') + 1)
    g = p.dropna(subset=['q']).groupby(['date_m', 'q'])['ret'].mean().unstack('q')
    g.columns = [f'Q{int(c)}' for c in g.columns]
    if 'Q5' in g.columns and 'Q1' in g.columns:
        g['Q5_Q1'] = g['Q5'] - g['Q1']
    return g


def newey_west_alpha(y, X=None, lags=12):
    """Run OLS y_t = a + b'X_t with Newey-West (lags) HAC SEs. Returns dict.

    If X is None, returns mean(y) with NW SE on the constant.
    """
    import statsmodels.api as sm
    yv = pd.Series(np.asarray(y, dtype='float64'), index=pd.Series(y).index).dropna()
    if X is None:
        Xc = pd.DataFrame({'const': 1.0}, index=yv.index)
    else:
        Xa = X.loc[yv.index].astype('float64')
        Xc = sm.add_constant(Xa, has_constant='add')
    mod = sm.OLS(yv.values.astype('float64'),
                 np.asarray(Xc.values, dtype='float64')).fit(
        cov_type='HAC', cov_kwds={'maxlags': lags})
    res = {
        'alpha':   mod.params[0],
        't_alpha': mod.tvalues[0],
        'p_alpha': mod.pvalues[0],
        'n':       int(mod.nobs),
    }
    return res
