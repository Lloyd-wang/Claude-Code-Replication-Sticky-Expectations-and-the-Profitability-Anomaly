"""
Table V — Explaining lambda (Panels A and B).

Panel A (analyst level): regress lambda_a on analyst characteristics.
Panel B (firm level): regress lambda_f on firm characteristics.
"""
import os
import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = '/Users/user/Desktop/replication'
CACHE = f'{ROOT}/cache'
OUT = f'{ROOT}/output'
DATA = f'{ROOT}/data'


def reg(df, y, xs):
    use = df[[y] + xs].dropna().replace([np.inf, -np.inf], np.nan).dropna()
    if len(use) < 100:
        return None
    X = sm.add_constant(use[xs].astype(float))
    yv = use[y].astype(float).values
    mod = sm.OLS(yv, X.values).fit(cov_type='HC1')
    return {
        'n':  int(mod.nobs),
        'r2': mod.rsquared,
        'coefs':  dict(zip(['const'] + xs, mod.params)),
        'tstats': dict(zip(['const'] + xs, mod.tvalues)),
    }


def fmt(d, k):
    if d is None or k not in d['coefs']: return ''
    return f"{d['coefs'][k]:.3f} (t={d['tstats'][k]:.2f})"


def panel_A():
    """Analyst-level regressions."""
    print('\n=== TABLE V PANEL A (analyst level) ===')
    a = pd.read_parquet(f'{CACHE}/analyst_lambda.parquet')
    # rename to match column names used in paper
    a = a.rename(columns={
        'exp_avg': 'Experience',
        'fexp_avg': 'FirmExperience',
        'iexp_avg': 'IndustryExperience',
        'cov_inds_avg': 'CoveredIndustries',
        'cov_firms_avg': 'CoveredFirms',
    })

    cols = []
    for xs in [['Experience'], ['FirmExperience'], ['IndustryExperience'],
               ['CoveredIndustries'], ['CoveredFirms'],
               ['FirmExperience', 'IndustryExperience',
                'CoveredIndustries', 'CoveredFirms']]:
        r = reg(a, 'lambda_a', xs)
        cols.append((xs, r))

    rows = []
    for i, (xs, r) in enumerate(cols, start=1):
        if r is None:
            rows.append({'col': f'({i})', 'n': 0}); continue
        row = {'col': f'({i})', 'n': r['n'], 'r2': f"{r['r2']:.4f}"}
        for v in ['Experience', 'FirmExperience', 'IndustryExperience',
                   'CoveredIndustries', 'CoveredFirms', 'const']:
            row[v] = fmt(r, v)
        rows.append(row)
    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))
    df_out.to_csv(f'{OUT}/table_05_panelA.csv', index=False)
    print(f"\nSaved {OUT}/table_05_panelA.csv")
    print("\nPaper Panel A:")
    print("  Experience: -0.005***   (col 1)")
    print("  Firm experience: -0.019***   (col 2)")
    print("  Industry experience: -0.010***   (col 3)")
    print("  Covered industries: 0.011***   (col 4)")
    print("  Covered firms: -0.003***   (col 5)")


def panel_B():
    print('\n=== TABLE V PANEL B (firm level) ===')
    m = pd.read_parquet(f'{CACHE}/master.parquet')
    m = m[(m['PENDS'].dt.year >= 1989) & (m['PENDS'].dt.year <= 2015)].copy()
    firm = pd.read_parquet(f'{CACHE}/firm_lambda_rho.parquet').drop(
        columns=['firm_size', 'eps_std'], errors='ignore')

    # Firm size, EPS volatility — same as before
    m_f = m[m['prc_t'].astype(float) > 5.0].copy()
    m_f['eps_p'] = m_f['eps_actual'].astype(float) / m_f['prc_t'].astype(float)
    s = pd.to_numeric(m_f['eps_p'], errors='coerce').replace([np.inf, -np.inf], np.nan)
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
    m_f['eps_p'] = s.values
    cov = m_f.groupby('permno').agg(
        at_mean=('at', 'mean'),
        prc_mean=('prc_t', 'mean'),
        eps_std=('eps_p', 'std'),
    ).reset_index()
    cov['firm_size'] = np.log(cov['at_mean'].astype(float))

    # SIC2
    msf = pd.read_parquet(f'{CACHE}/crsp_msf.parquet')
    sic = msf.groupby('permno')['siccd'].agg(
        lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan).reset_index()
    sic['sic2'] = (sic['siccd'] // 100).astype('Int64')
    cov = cov.merge(sic[['permno', 'sic2']], on='permno', how='left')

    # Forecast dispersion: SD across analysts (from detail history) divided by price
    detail = pd.read_parquet(f'{CACHE}/ibes_detail.parquet')
    detail = detail.rename(columns={'TICKER': 'ticker'})
    link = pd.read_parquet(f'{CACHE}/ibes_link.parquet')[['ticker', 'permno']].drop_duplicates()
    link['permno'] = link['permno'].astype('int64')
    detail = detail.merge(link, on='ticker', how='inner')
    # Filter to FPI=1 (current FY)
    detail = detail[detail['FPI'].astype(str) == '1']
    # Per (permno, FPEDATS), compute SD of analyst forecasts at FYE
    disp_per_fy = detail.groupby(['permno', 'FPEDATS'])['VALUE'].agg(
        ['std', 'count']).reset_index()
    disp_per_fy = disp_per_fy[disp_per_fy['count'] >= 2].rename(columns={'std': 'fc_sd'})
    # Avg per firm
    disp_firm = disp_per_fy.groupby('permno', as_index=False).agg(
        forecast_disp=('fc_sd', 'mean'))
    cov_full = cov.merge(disp_firm, on='permno', how='left')
    # 5xIQR trim
    s = pd.to_numeric(cov_full['forecast_disp'], errors='coerce').replace([np.inf,-np.inf], np.nan)
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
    s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
    cov_full['forecast_disp'] = s.values

    # Within-industry dispersions
    firm_eps_lvl = m_f.groupby('permno', as_index=False).agg(eps_p_avg=('eps_p', 'mean'))
    cov_full = cov_full.merge(firm_eps_lvl, on='permno', how='left')
    # forecast levels per firm via medianfirm-FYE forecast / price
    detail2 = detail.copy()
    detail2 = detail2.merge(cov_full[['permno', 'prc_mean']], on='permno', how='left')
    detail2['med_p'] = detail2['VALUE'].astype(float) / detail2['prc_mean'].astype(float)
    firm_med = detail2.groupby('permno', as_index=False).agg(med_p_avg=('med_p', 'mean'))
    cov_full = cov_full.merge(firm_med, on='permno', how='left')

    by_ind = cov_full.dropna(subset=['sic2']).groupby('sic2').agg(
        ind_disp=('med_p_avg', 'std'),
        ind_eps_disp=('eps_p_avg', 'std'),
    ).reset_index()
    cov_full = cov_full.merge(by_ind, on='sic2', how='left')

    # Trim cross-section
    for c in ['eps_std', 'forecast_disp', 'ind_disp', 'ind_eps_disp']:
        s = pd.to_numeric(cov_full[c], errors='coerce').replace([np.inf,-np.inf], np.nan)
        q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1; med = s.median()
        s.loc[(s < med - 5 * iqr) | (s > med + 5 * iqr)] = np.nan
        cov_full[c] = s.values

    df = firm.merge(cov_full[['permno', 'firm_size', 'eps_std',
                               'forecast_disp', 'ind_disp', 'ind_eps_disp']],
                    on='permno', how='left')

    cols = []
    for xs in [['firm_size'], ['eps_std'], ['forecast_disp'],
               ['ind_disp'], ['ind_eps_disp'],
               ['firm_size', 'eps_std', 'forecast_disp', 'ind_disp', 'ind_eps_disp']]:
        r = reg(df, 'lambda_f', xs)
        cols.append((xs, r))

    rows = []
    for i, (xs, r) in enumerate(cols, start=1):
        if r is None: rows.append({'col': f'({i})', 'n': 0}); continue
        row = {'col': f'({i})', 'n': r['n'], 'r2': f"{r['r2']:.4f}"}
        for v in ['firm_size', 'eps_std', 'forecast_disp', 'ind_disp',
                   'ind_eps_disp', 'const']:
            row[v] = fmt(r, v)
        rows.append(row)
    df_out = pd.DataFrame(rows)
    print(df_out.to_string(index=False))
    df_out.to_csv(f'{OUT}/table_05_panelB.csv', index=False)
    print(f'Saved {OUT}/table_05_panelB.csv')
    print('\nPaper Panel B:')
    print('  Firm size: -0.010**, EPS volatility: 2.210***')
    print('  Firm forecast disp: -0.037, Within-ind forecast disp: -2.563***')
    print('  Within-ind EPS disp: -2.010***')


if __name__ == '__main__':
    panel_A()
    panel_B()
