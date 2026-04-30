"""
Table VI — Forecast errors and anomaly signals.

Panel A: dep var = (pi_t - F_{t-1} pi_t) / P_{t-2}
  (1) on cf_{f,t-1}
  (2) on dcf_{f,t-1}
  (3) on mom_{f,t-1}

Panel B: dep var = (pi_t - F_{t-2} pi_t) / P_{t-2}
  same, with t-2 versions of the signal

Standard errors double-clustered at firm and year level.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


def cluster_se(model, df, cluster_cols):
    y = model.model.endog; X = model.model.exog
    n, k = X.shape
    def cov(g):
        groups = pd.Series(g).astype('category').cat.codes.values
        u = (y - X @ model.params)
        XtX_inv = np.linalg.pinv(X.T @ X)
        S = np.zeros((k, k))
        for gid in np.unique(groups):
            idx = groups == gid
            xu = (X[idx].T @ u[idx]).reshape(-1, 1)
            S += xu @ xu.T
        return XtX_inv @ S @ XtX_inv
    V1 = cov(df[cluster_cols[0]].values)
    V2 = cov(df[cluster_cols[1]].values)
    g12 = (df[cluster_cols[0]].astype(str) + '|' +
           df[cluster_cols[1]].astype(str)).values
    V12 = cov(g12)
    V = V1 + V2 - V12
    return np.sqrt(np.maximum(np.diag(V), 0))


def reg(df, y, xs):
    use = df[[y] + xs + ['permno', 'fyear']].dropna()
    use = use.replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 100:
        return None
    X = sm.add_constant(use[xs].astype(float))
    yv = use[y].astype(float).values
    mod = sm.OLS(yv, X.values).fit()
    se = cluster_se(mod, use, ('permno', 'fyear'))
    return {
        'n':  int(mod.nobs),
        'r2': mod.rsquared,
        'coefs':  dict(zip(['const'] + xs, mod.params)),
        'tstats': dict(zip(['const'] + xs, mod.params / se)),
    }


def fmt(d, k):
    if d is None or k not in d['coefs']:
        return ''
    return f"{d['coefs'][k]:.4f} (t={d['tstats'][k]:.2f})"


def main():
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()
    m['fyear'] = m['PENDS'].dt.year

    # signals available at t-1 (last announcement before fiscal year t):
    # cf_{f,t-1} from Compustat = cf_lag1 in master? We had cf coming from
    # merge with PENDS_t — so master's `cf` is for FY t. We want cf at t-1.
    # That maps to cf_lag1.
    m['cf_t1']  = m['cf_lag1']
    m['cf_t2']  = m['cf_lag2']
    m['dcf_t1'] = m['cf_lag1'] - m['cf_lag2']
    m['dcf_t2'] = m['cf_lag2'] - m['cf_lag3']

    # mom_{f,t-h}: cumulative return over months [pends_lag_h - 12, pends_lag_h - 2]
    msf = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')[['permno', 'date', 'ret']].copy()
    msf['date_m'] = msf['date'].dt.to_period('M')
    msf['lr'] = np.log1p(pd.to_numeric(msf['ret'], errors='coerce'))
    msf = msf.dropna(subset=['lr'])

    # build a dict for fast lookup
    grouped = {pid: g for pid, g in msf.groupby('permno', sort=False)}

    def cumret(pid, end_period, n_months=11):
        if pid not in grouped:
            return np.nan
        g = grouped[pid]
        sp = end_period - n_months  # 11 months window: lag2..lag12
        ep = end_period
        m_mask = (g['date_m'] >= sp) & (g['date_m'] <= ep)
        s = g.loc[m_mask, 'lr']
        if len(s) >= 8:
            return float(np.expm1(s.sum()))
        return np.nan

    def add_mom(df, lag_period_col, out_name):
        # end_period = period of (lag fy end) - 2
        per = df[lag_period_col].dt.to_period('M') - 2
        out = np.array([cumret(int(p), e) for p, e in zip(df['permno'].values, per.values)])
        df[out_name] = out
        return df

    print('Computing mom_t1 and mom_t2 ...')
    m = add_mom(m, 'pends_lag1', 'mom_t1')
    m = add_mom(m, 'pends_lag2', 'mom_t2')

    # Trim
    for c in ['mom_t1', 'mom_t2', 'dcf_t1', 'dcf_t2']:
        s = pd.to_numeric(m[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
        s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
        m[c] = s.values

    # Panel A
    a_cf  = reg(m, 'fe1', ['cf_t1'])
    a_dcf = reg(m, 'fe1', ['dcf_t1'])
    a_mom = reg(m, 'fe1', ['mom_t1'])

    # Panel B
    b_cf  = reg(m, 'fe2', ['cf_t2'])
    b_dcf = reg(m, 'fe2', ['dcf_t2'])
    b_mom = reg(m, 'fe2', ['mom_t2'])

    rows = []
    for label, regs, signals in [
        ('PANEL A', [a_cf, a_dcf, a_mom], ['cf_t1', 'dcf_t1', 'mom_t1']),
        ('PANEL B', [b_cf, b_dcf, b_mom], ['cf_t2', 'dcf_t2', 'mom_t2']),
    ]:
        rows.append({'col': label})
        for i, (r, sig) in enumerate(zip(regs, signals), start=1):
            if r is None:
                continue
            rows.append({'col': f'({i}) {sig}', 'n': r['n'], 'r2': f"{r['r2']:.4f}",
                         'coef': fmt(r, sig)})
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(f'{OUT}/table_06_fe_signals.csv', index=False)
    print(f"\nSaved {OUT}/table_06_fe_signals.csv")
    print('\nPaper Panel A: cf_t1=0.018*** (t=6.31), dcf_t1=0.016*** (t=5.96), mom_t1=0.006*** (t=7.97)')
    print('Paper Panel B: cf_t2=0.040*** (t=7.75), dcf_t2=0.017*** (t=3.96), mom_t2=0.007*** (t=5.14)')


if __name__ == '__main__':
    main()
