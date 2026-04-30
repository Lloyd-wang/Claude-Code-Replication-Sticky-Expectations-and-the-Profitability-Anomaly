"""
Figure 3 — Monte Carlo simulations of t-statistics under H0 (lambda=0).

Procedure (per paper, Section IV):
  Calibration: r=0.03, sigma_eps=0.027, sigma_u=0.022, rho=0.27
  - Each round: simulate 2000 firms over 11 (or 12) consecutive years.
  - For each firm, compute eps_t = s_{t-1} + eps_t, s_t = rho*s_{t-1} + u_t.
    Returns: R_{t+1} = eps_{t+1} + u_{t+1}/(1+r-rho).
  - For each firm, estimate lambda_hat by regressing eps_{t+1} on u_t (over the
    11-year sample) — under the null this is zero in expectation.
  - Allocate firms into quintiles of lambda_hat (each quintile has 400 firms).
  - For each quintile, build a long-short portfolio in which each firm is
    weighted by its rank in past profitability (or change in profitability),
    normalized to range [-0.5, +0.5].
  - Regress portfolio returns on lambda_hat quintile dummies and recover the
    t-statistic on the highest quintile dummy.
  - Repeat 10000 (paper) - we do 1000 for speed, with a flag.

Save histograms (Panel A: cf signal=pi_t; Panel B: dcf signal=pi_t - pi_{t-1}).
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/Users/user/Desktop/replication'
OUT = f'{ROOT}/output'

# Calibration constants
# Following paper footnote 4:
#   target ρ_π = persistence of EPS/at  (from Table IV Panel B)
#   target σ_π = vol of EPS/at          (from Table IV Panel B)
#   R² = 0.7 (paper assumption)
# Then ρ = ρ_π / R², σ_ε = sqrt(1-R²) σ_π, σ_u = sqrt((1-ρ²)*R²) σ_π.
# Paper used (ρ_π=0.19, σ_π=0.05) to get (ρ=0.27, σ_ε=0.027, σ_u=0.022).
# Our data give (ρ_π=0.10, σ_π=0.035). To preserve paper's calibration as
# robustness benchmark we keep paper's parameters.
R = 0.03
SIGMA_EPS = 0.027
SIGMA_U   = 0.022
RHO       = 0.27


def one_simulation(rng, N=2000, T=12):
    """Simulate one panel and return t-stats for cf and dcf double-sort."""
    # signals s_t = rho * s_{t-1} + u_t
    u = rng.normal(0.0, SIGMA_U, size=(N, T))
    s = np.zeros((N, T))
    s[:, 0] = u[:, 0] / np.sqrt(max(1 - RHO ** 2, 1e-9))  # stationary init
    for t in range(1, T):
        s[:, t] = RHO * s[:, t - 1] + u[:, t]
    eps = rng.normal(0.0, SIGMA_EPS, size=(N, T))
    pi = np.empty((N, T))
    pi[:, 0] = eps[:, 0]                # no s_{-1}; init pi
    pi[:, 1:] = s[:, :-1] + eps[:, 1:]   # pi_{t} = s_{t-1} + eps_t for t>=1

    # Returns R_{t+1} = eps_{t+1} + u_{t+1}/(1+r-rho)
    ret = eps + u / (1 + R - RHO)        # shape (N, T)

    # For each firm, estimate lambda_hat by OLS regressing eps_{t+1} on u_t
    # We have eps_t and u_t for t=0..T-1. Use eps[t+1] vs u[t] for t=0..T-2
    et = eps[:, 1:T]   # eps_{t+1}, t=0..T-2  shape (N, T-1)
    ut = u[:, 0:T-1]   # u_t,        t=0..T-2
    et_m = et.mean(axis=1, keepdims=True)
    ut_m = ut.mean(axis=1, keepdims=True)
    cov = ((et - et_m) * (ut - ut_m)).sum(axis=1)
    var_u = ((ut - ut_m) ** 2).sum(axis=1)
    lam_hat = np.where(var_u > 0, cov / var_u, 0.0)

    # Quintile of lam_hat
    q_lam = pd.qcut(lam_hat, 5, labels=False, duplicates='drop')

    def t_for_signal(sig):
        # sig has shape (N, T) - the firm's profitability signal at each t.
        # For each time t (>=1), rank firms by sig at t-1, normalize to [-0.5, 0.5],
        # and form weighted portfolio of returns at t+1. (paper says past sig
        # predicting return: use sig_t to predict R_{t+1}.)
        out_q = np.zeros((5, T - 2))  # we have ret_{t+1} for t=1..T-2
        for ti in range(0, T - 2):
            past = sig[:, ti]
            # per-quintile: rank within quintile? paper says "per quintile q of lam_hat,
            # we compute realized returns of long-short portfolio in which stocks are
            # weighted by their rank in terms of past profitability, normalized to [-0.5,0.5]"
            for q in range(5):
                mask = (q_lam == q)
                if mask.sum() == 0:
                    continue
                rk = pd.Series(past[mask]).rank() - 1
                if len(rk) > 1:
                    w = rk / (len(rk) - 1) - 0.5
                else:
                    w = np.zeros(len(rk))
                out_q[q, ti] = (w.values * ret[mask, ti + 1]).sum() / max(np.abs(w).sum(), 1e-9)
        # regress R_{q,t} on quintile dummies (q=2..5) with q=1 reference
        # We have time-series outputs across T-2 periods, 5 quintiles.
        # Take series-mean of each quintile, compute t-stat of beta_5
        # Stack into long format
        df = pd.DataFrame(out_q.T, columns=[f'q{i+1}' for i in range(5)])
        df = df.stack().reset_index().rename(columns={
            'level_0': 'time', 'level_1': 'qcat', 0: 'r'})
        # Encode dummies
        df['d2'] = (df['qcat'] == 'q2').astype(int)
        df['d3'] = (df['qcat'] == 'q3').astype(int)
        df['d4'] = (df['qcat'] == 'q4').astype(int)
        df['d5'] = (df['qcat'] == 'q5').astype(int)
        import statsmodels.api as sm
        X = sm.add_constant(df[['d2', 'd3', 'd4', 'd5']])
        y = df['r'].values
        try:
            mod = sm.OLS(y, X.values).fit()
            return float(mod.tvalues[4])  # t on d5
        except Exception:
            return np.nan

    t_cf = t_for_signal(pi)               # past profit
    delta = np.zeros_like(pi)
    delta[:, 1:] = pi[:, 1:] - pi[:, :-1]
    t_dcf = t_for_signal(delta)
    return t_cf, t_dcf


def main(n_sims=1000, seed=42):
    rng = np.random.default_rng(seed)
    t_cfs = np.zeros(n_sims)
    t_dcfs = np.zeros(n_sims)
    for i in range(n_sims):
        t_cfs[i], t_dcfs[i] = one_simulation(rng)
        if (i + 1) % 100 == 0:
            print(f'  sim {i+1}/{n_sims}: mean t_cf={t_cfs[:i+1].mean():.3f}, '
                  f'mean t_dcf={t_dcfs[:i+1].mean():.3f}')

    # Save raw t-stats
    pd.DataFrame({'t_cf': t_cfs, 't_dcf': t_dcfs}).to_csv(
        f'{OUT}/figure_03_simulation.csv', index=False)

    # Plot histograms
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(t_cfs, bins=40, density=True, color='gray', edgecolor='black')
    axes[0].axvline(0, color='red', ls='--')
    axes[0].set_xlim(-10, 5)
    axes[0].set_title(f'Panel A: cf signal\nMean t = {t_cfs.mean():.2f}, '
                      f'frac t>2: {(t_cfs > 2).mean():.3%}')
    axes[1].hist(t_dcfs, bins=40, density=True, color='gray', edgecolor='black')
    axes[1].axvline(0, color='red', ls='--')
    axes[1].set_xlim(-10, 5)
    axes[1].set_title(f'Panel B: dcf signal\nMean t = {t_dcfs.mean():.2f}, '
                      f'frac t>2: {(t_dcfs > 2).mean():.3%}')
    plt.suptitle('Figure 3: t-statistics under H0 of rational expectations')
    plt.tight_layout()
    plt.savefig(f'{OUT}/figure_03_simulation.png', dpi=150)
    print(f'Saved {OUT}/figure_03_simulation.png')
    print(f'\nPaper: Panel A mean t = -3.3, Panel B mean t = -0.3')
    print(f'Paper: Panel A frac t>2 = 0%, Panel B frac t>2 = 1.5%')


if __name__ == '__main__':
    main(n_sims=1000)
