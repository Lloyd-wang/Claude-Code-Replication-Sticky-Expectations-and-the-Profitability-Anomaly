"""
Figure 3 robustness — Monte Carlo with calibration computed from OUR data
(Table IV Panel B). Uses ρ_π = 0.10, σ_π = 0.035, R² = 0.7.

Paper's calibration: ρ_π=0.19, σ_π=0.05.
"""
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figure_03_simulation as f3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = '/Users/user/Desktop/replication'
OUT = f'{ROOT}/output'

# Recalibrate using our Table IV stats
RHO_PI = 0.102
SIGMA_PI = 0.035
R2 = 0.7

f3.RHO = RHO_PI / R2  # 0.146
f3.SIGMA_EPS = np.sqrt(1 - R2) * SIGMA_PI                   # 0.019
f3.SIGMA_U   = np.sqrt((1 - f3.RHO**2) * R2) * SIGMA_PI     # 0.029
print(f'Calibration with our data: rho={f3.RHO:.3f}, sigma_eps={f3.SIGMA_EPS:.4f}, sigma_u={f3.SIGMA_U:.4f}')


if __name__ == '__main__':
    rng = np.random.default_rng(42)
    n_sims = 1000
    t_cfs = np.zeros(n_sims); t_dcfs = np.zeros(n_sims)
    for i in range(n_sims):
        t_cfs[i], t_dcfs[i] = f3.one_simulation(rng)
        if (i+1) % 100 == 0:
            print(f'  sim {i+1}/{n_sims}: mean t_cf={t_cfs[:i+1].mean():.3f}, mean t_dcf={t_dcfs[:i+1].mean():.3f}')

    pd.DataFrame({'t_cf': t_cfs, 't_dcf': t_dcfs}).to_csv(
        f'{OUT}/figure_03b_simulation_ourcal.csv', index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(t_cfs, bins=40, density=True, color='gray', edgecolor='black')
    axes[0].axvline(0, color='red', ls='--')
    axes[0].set_xlim(-10, 5)
    axes[0].set_title(f'Panel A: cf signal  (mean t={t_cfs.mean():.2f}, frac t>2: {(t_cfs>2).mean():.2%})')
    axes[1].hist(t_dcfs, bins=40, density=True, color='gray', edgecolor='black')
    axes[1].axvline(0, color='red', ls='--')
    axes[1].set_xlim(-10, 5)
    axes[1].set_title(f'Panel B: Δcf signal  (mean t={t_dcfs.mean():.2f}, frac t>2: {(t_dcfs>2).mean():.2%})')
    plt.suptitle('Figure 3 (our calibration): t-stats under H₀ rational expectations')
    plt.tight_layout()
    plt.savefig(f'{OUT}/figure_03b_simulation_ourcal.png', dpi=150)
    print(f'Saved {OUT}/figure_03b_simulation_ourcal.png')
    print(f'Paper: Panel A mean t = -3.3, Panel B mean t = -0.3')
