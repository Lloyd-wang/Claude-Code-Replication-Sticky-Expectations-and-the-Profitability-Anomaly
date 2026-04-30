"""
Table III — Estimating expectation stickiness.

Panel A: dependent var = (pi_t - F_{t-1} pi_t) / P_{t-2}    [forecast error]
  (1) on (F_{t-1} pi_t - F_{t-2} pi_t) / P_{t-2}            [revision]
  (2) on F_{t-1} pi_t / P_{t-2} and F_{t-2} pi_t / P_{t-2}  [revision components]
  (3) on revision and (pi_{t-1} - pi_{t-2}) / P_{t-2}        [revision + trend]

Panel B: dependent var = (F_{t-1} pi_t - F_{t-2} pi_t) / P_{t-3}
  (1) on (F_{t-2} pi_t - F_{t-3} pi_t) / P_{t-3}
  (2) on F_{t-2} pi_t / P_{t-3} and F_{t-3} pi_t / P_{t-3}
  (3) on prior revision and (pi_{t-2} - pi_{t-3}) / P_{t-3}

Standard errors are double-clustered at the firm and year level.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'


def cluster_se(model, df, cluster_cols):
    """Two-way clustered SEs (Cameron-Gelbach-Miller / Petersen)."""
    # Use statsmodels' cov_type='cluster' twice via Fama-MacBeth-style adjustment.
    from statsmodels.regression.linear_model import OLS
    y = model.model.endog
    X = model.model.exog
    n, k = X.shape
    # Cluster by each dimension separately, then by their interaction
    def cluster_cov(g):
        groups = pd.Series(g).astype('category').cat.codes.values
        u = (y - X @ model.params)
        # OLS sandwich: V = (X'X)^-1 sum_g (X_g' u_g)(X_g' u_g)' (X'X)^-1
        XtX_inv = np.linalg.pinv(X.T @ X)
        S = np.zeros((k, k))
        for g_id in np.unique(groups):
            idx = groups == g_id
            Xg = X[idx]
            ug = u[idx]
            xu = (Xg.T @ ug).reshape(-1, 1)
            S += xu @ xu.T
        return XtX_inv @ S @ XtX_inv

    V1 = cluster_cov(df[cluster_cols[0]].values)
    V2 = cluster_cov(df[cluster_cols[1]].values)
    g12 = (df[cluster_cols[0]].astype(str) + '|' +
           df[cluster_cols[1]].astype(str)).values
    V12 = cluster_cov(g12)
    V = V1 + V2 - V12
    se = np.sqrt(np.maximum(np.diag(V), 0))
    return se


def reg(df, y_name, x_names):
    use = df[[y_name] + x_names + ['permno', 'fyear']].dropna()
    use = use.replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 50:
        return None
    y = use[y_name].astype(float).values
    X = sm.add_constant(use[x_names].astype(float))
    mod = sm.OLS(y, X.values).fit()
    se = cluster_se(mod, use, ('permno', 'fyear'))
    out = {
        'y': y_name,
        'n': int(mod.nobs),
        'r2': mod.rsquared,
        'coefs': dict(zip(['const'] + x_names, mod.params)),
        'tstats': dict(zip(['const'] + x_names, mod.params / se)),
    }
    return out


def fmt(d, key):
    if d is None or key not in d['coefs']:
        return ''
    return f"{d['coefs'][key]:.3f} (t={d['tstats'][key]:.2f})"


def main():
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()
    m['fyear'] = m['PENDS'].dt.year
    print(f'rows: {len(m):,}')

    # Panel A: dependent var = fe1 = (pi_t - F1)/P_{t-2}
    a1 = reg(m, 'fe1', ['rev1'])
    a2 = reg(m, 'fe1', ['F1_p2', 'F2_p2'])
    a3 = reg(m, 'fe1', ['rev1', 'trend'])

    # Panel B: dependent var = (F_{t-1}pi - F_{t-2}pi)/P_{t-3}
    # Note: rev1_p3 column already computed
    # We need also (F_{t-2}pi - F_{t-3}pi)/P_{t-3} = rev2 (already in master)
    b1 = reg(m, 'rev1_p3', ['rev2'])
    b2 = reg(m, 'rev1_p3', ['F2_p3', 'F3_p3'])
    # trend at lag = (pi_{t-2} - pi_{t-3}) / P_{t-3}
    m['trend_lag'] = (m['eps_lag2'] - m['eps_lag3']) / m['prc_lag3']
    s = pd.Series(m['trend_lag']).replace([np.inf, -np.inf], np.nan)
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
    m['trend_lag'] = s.values
    b3 = reg(m, 'rev1_p3', ['rev2', 'trend_lag'])

    panels = {
        'PANEL A: dep = (pi_t - F1)/P_{t-2}': [
            ('(1)', a1), ('(2)', a2), ('(3)', a3),
        ],
        'PANEL B: dep = (F1 - F2)/P_{t-3}': [
            ('(1)', b1), ('(2)', b2), ('(3)', b3),
        ],
    }

    rows_out = []
    for header, regs in panels.items():
        rows_out.append({'col1': header})
        for label, r in regs:
            if r is None:
                continue
            rows_out.append({'col1': label, 'n': r['n'], 'r2': f"{r['r2']:.4f}",
                              'rev1': fmt(r, 'rev1'), 'F1_p2': fmt(r, 'F1_p2'),
                              'F2_p2': fmt(r, 'F2_p2'), 'trend': fmt(r, 'trend'),
                              'rev2': fmt(r, 'rev2'),
                              'F2_p3': fmt(r, 'F2_p3'), 'F3_p3': fmt(r, 'F3_p3'),
                              'trend_lag': fmt(r, 'trend_lag')})

    out = pd.DataFrame(rows_out)
    print(out.to_string(index=False))
    out.to_csv(f'{OUT}/table_03_stickiness.csv', index=False)
    print(f"\nSaved {OUT}/table_03_stickiness.csv")

    # Implied lambda from b
    if a1 is not None:
        b = a1['coefs']['rev1']
        lam = b / (1 + b)
        print(f"\nPanel A (1) b = {b:.3f}, implied lambda = b/(1+b) = {lam:.3f}")
        print("Paper: b=0.165, lambda=0.14")
    if b1 is not None:
        b = b1['coefs']['rev2']
        print(f"Panel B (1) b = {b:.3f} (lambda directly). Paper b=0.063 (lambda=0.06)")


if __name__ == '__main__':
    main()
