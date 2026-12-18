"""
plot heating rate vs B wiggle amplitude for varying ODT evap set points
"""
from base_code import dependencies # adds analysis paths to sys.path
from base_code.settings import load_dfs, style
from base_code.heating import linear, avg_df, heating_fit

# preamble
from matplotlib.ticker import LogLocator, StrMethodFormatter, NullFormatter

from constants import *
from matplotlib.lines import Line2D
from uncertainties import ufloat
import uncertainties.unumpy as unp
from scipy.optimize import curve_fit

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

# this selects all files that are not excluded e.g. have exclude = 0
files =  [#'2026-12-03_N_e.csv',
        '2026-12-11_B_e.csv',
        '2026-12-11_C_e.csv',
        # '2026-12-11_G_e.csv'
        # '2026-12-14_N_e.csv'
        ]

############## LOAD DATA ##############

dfs = load_dfs(files)
xparam = 'time (ms)'
group_by = ['odts_added']

dfs['odts_added'] = dfs['odt1']+dfs['odt2']
avg = avg_df(dfs, group_by, xparam)

############## FITTING ##############
# one row per (freq, Vpp); fit slopes and derived quantities are ufloats

t_fit_max = 100 # ms; points at or after this are plotted but not fit

# fit heating rate and plot
fits, unique_odt1s = heating_fit(dfs, avg, group_by, xparam, t_fit_max, subtract_bg_heating=False)

### summary: asqzeta, C, heating vs omega/EF
# heating across the top; atom loss below, linear (left) and log-log (right)
fig, ax_zetaC = plt.subplot_mosaic([['heating', 'heating'], ['loss', 'loss_log']],
                                   figsize=(12,8), constrained_layout=True)
axs_zetaC_flat = [ax_zetaC['heating'], ax_zetaC['loss']]
ax_loglog = ax_zetaC['loss_log']

mod = fits

xx_all = mod['EF'] # kHz
exx = np.zeros(xx_all.shape)*1e3

yy = mod['heating'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)


for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    st =  style(unique_odt1s.index(r['odts_added']), i2=0, bg=False)
    axs_zetaC_flat[0].errorbar(x, y, yerr=ey, xerr = ex, linestyle='',
                color=st['color'], markerfacecolor=st['mfc'],
                markeredgecolor=st['mec'],
                 label=f'EF: {r['EFkHz_int'].n:.2f}$\\pm${r['EFkHz_int'].s:.2f} kHz'
)

yy = mod['N_slope'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    st =  style(unique_odt1s.index(r['odts_added']), i2=0, bg=False)
    axs_zetaC_flat[1].errorbar(x, y, yerr=ey, xerr = ex,  linestyle='',
                color=st['color'], markerfacecolor=st['mfc'],
                markeredgecolor=st['mec']
                )
    # sign flipped so that loss is positive on the log axis
    ax_loglog.errorbar(x, -y, yerr=ey, xerr = ex,  linestyle='',
                color=st['color'], markerfacecolor=st['mfc'],
                markeredgecolor=st['mec']
                )

ax_loglog.set_xscale('log')
ax_loglog.set_yscale('log')

# power law fit: straight line in log-log space, weighted by the slope errors
x_fit = np.asarray(xx_all, dtype=float)
# log needs a positive loss, so points where N grew (slope >= 0) are left out
good = (-yy_n > 0) & (yy_s > 0)
if (~good).any():
    print(f'log-log fit: skipping {(~good).sum()} of {good.size} points, EF =',
          np.round(x_fit[~good], 2), 'kHz')
if good.sum() > 2:
    popt, pcov = curve_fit(linear, np.log(x_fit[good]), np.log(-yy_n[good]),
                           sigma=yy_s[good]/-yy_n[good])
    perr = np.sqrt(np.diag(pcov))
    xs = np.linspace(x_fit[good].min(), x_fit[good].max(), 100)
    ax_loglog.plot(xs, np.exp(linear(np.log(xs), *popt)), marker='', linestyle='-', color='grey',
                   label=f'slope = {popt[0]:.2f} $\\pm$ {perr[0]:.2f}')
    ax_loglog.legend()
    print(f'atom loss vs EF log-log slope: {popt[0]:.2f} +/- {perr[0]:.2f}')
else:
    print('log-log fit: fewer than 3 usable points, no fit')
# label the log EF axis with plain numbers
ax_loglog.xaxis.set_major_locator(LogLocator(subs=(1, 1.5, 2, 3, 5)))
ax_loglog.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
ax_loglog.xaxis.set_minor_formatter(NullFormatter())
ax_loglog.set_ylabel(r'log(Atom loss $-dN/dt$ [1/ms])')
ax_loglog.set_xlabel(r"log($E_F$ [kHz])")

# axs_zetaC_flat[0].legend()
# plain numbers on the linear EF axes (no scientific notation or offset)
for ax in axs_zetaC_flat:
    ax.ticklabel_format(axis='x', style='plain', useOffset=False)
axs_zetaC_flat[0].set_ylabel(r'Heating $\dot{E}$ [kHz/ms]')
axs_zetaC_flat[1].set_ylabel(r'Atom loss [1/ms]')
axs_zetaC_flat[0].set_xlabel(r"$E_F$ [kHz]")
axs_zetaC_flat[1].set_xlabel(r"$E_F$ [kHz]")



############## LOAD DATA ##############
files =  ['2026-12-11_F_e.csv']
df = load_dfs(files)
xparam = 'time (ms)'

plotting_params = ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
avg = df.groupby(['time (ms)'])[plotting_params].agg(['mean', 'sem'])
avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

popts, __ = curve_fit(linear, avg.index, avg['EkHz_mean'])

axs[0].errorbar(avg.index, avg['EkHz_mean'], yerr = avg['EkHz_sem'], ls="", **style(0, -1, False))
axs[0].plot(avg.index, linear(avg.index, *popts), ls="-", marker="", **style(0, -1, False))

axs[1].errorbar(avg.index, avg['EFkHz_mean'], yerr = avg['EFkHz_sem'], ls="", **style(0, -1, False))
axN = axs[1].twinx()
axN.errorbar(avg.index, avg['N_mean'], yerr = avg['N_sem'], ls="", **style(2, -1, False))
axN.set_ylabel("N", color=style(2, -1, False)['mec'])
axs[1].set_ylabel("$E_F$ [kHz]", color=style(0, -1, False)['mec'])
axN.tick_params(axis='y', colors=style(2, -1, False)['mec'])
axs[1].tick_params(axis='y', colors=style(0, -1, False)['mec'])

dEs=[]
edEs =  []
for i, t in enumerate(avg.index):
     if i <= 2:
          continue
     popts, pcovs = curve_fit(linear, avg.index[:i+1], avg['EkHz_mean'][:t])
     perrs = np.sqrt(np.diag(pcovs))
     dEs.append(popts[0])
     edEs.append(perrs[0])

# dEs = (avg['EkHz_mean'] - avg['EkHz_mean'].iloc[0])/(avg.index - avg.index[0])
axs[2].errorbar(avg.index[3:], dEs, yerr=edEs, ls="", **style(0, -1, False))

axs[0].set_ylabel("E [kHz]")
axs[2].set_ylabel("$\\dot{E}$ [kHz/ms]")
axs[2].set_xlabel("time [ms]")