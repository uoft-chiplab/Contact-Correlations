"""
plot heating rate vs B wiggle amplitude
"""

# preamble
from base_code import dependencies # adds analysis paths to sys.path
from base_code.settings import load_dfs, style
from base_code.heating import linear, zeta_and_C, get_Bamp, avg_df, heating_fit

from scipy.optimize import curve_fit
from matplotlib.lines import Line2D
from uncertainties import ufloat
import uncertainties.unumpy as unp

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

# this selects all files that are not excluded e.g. have exclude = 0
files =  [#'2026-12-03_N_e.csv',
        # '2026-12-10_N_e.csv',
        '2026-12-15_D_e.csv',
        '2026-12-17_C_e.csv'
        ]

fnames = [f[:-6] for f in files] # remove file extension
figname = "_".join(fnames)

############## LOAD DATA ##############
xparam = 'time (ms)'
plotting_params = ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
params_ylabels = ['ToTF', 'T [uK]', 'EF [kHz]', 'N','E [kHz]']

dfs = load_dfs(files)

t_fit_max = 180  # ms; points at or after this are plotted but not fit
group_by = ['freq', 'Vpp']
avg = avg_df(dfs, group_by, xparam)

# plot and fit heating rates
fits, unique_freqs = heating_fit(dfs, avg, group_by, xparam, t_fit_max, subtract_bg_heating=False)
# plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/bg209_heating_fits_{figname}.pdf")

### summary: asqzeta, C, heating vs omega/EF
fig, ax_zetaC = plt.subplots(1, 1, figsize=(9,5), sharex=True)
axs_zetaC_flat = ax_zetaC

mod = fits

xx_all = mod['freq']*1e3

yy = mod['heating'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

xx_plot = np.linspace(np.min(xx_all), np.max(xx_all), 100)

for (_, r), x, y, ey in zip(mod.iterrows(), xx_all, yy_n, yy_s):
    if r['freq'] == 0:
        st = style(0, 0, bg=True)
    else:
        st = style(unique_freqs.index(r['freq']), 0, bg=False)

    if y > 0:
        axs_zetaC_flat.errorbar(x, y, yerr=ey, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'],
                    label=f'{r['freq']*1e3:.2f}')
    elif r['freq'] == 0:
        axs_zetaC_flat.axhline(y, ls="--", color=st['mfc'], marker="", label="background")#(xlabel=r'Frequency (kHz)', xscale='log')
        axs_zetaC_flat.axhspan(y-ey, y+ey, color=st['color'], alpha=0.1)

yy = mod['asqzeta'].values

yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

axs_zetaC_flat.set_ylabel(r'Heating $\dot{E}$ [kHz/ms]')

axs_zetaC_flat.set(xlabel=r'Frequency (kHz)', xscale='log')

axs_zetaC_flat.legend(bbox_to_anchor=(1, 0.8), title='Frequency (kHz)')
fig.tight_layout()

plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/bg209_heating_{figname}.pdf")