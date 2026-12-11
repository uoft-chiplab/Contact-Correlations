"""
plot heating rate vs B wiggle amplitude
"""

# preamble
import os
import sys
# Analysis Scripts/
root = os.path.dirname(os.path.dirname(os.getcwd()))

# Fast-Modulation-Contact-Correlation-Project\analysis
analysis_folder = 'f:\\Analysis Scripts\\analysis'
if analysis_folder not in sys.path:
	sys.path.append(analysis_folder)

from data_class import Data
from library import deBroglie, deBroglie_kHz, a97, chi_sq, mK, hbar, h, kB, pi, \
	plt_settings, markers, tintshade, tint_shade_color
from constants import *
from scipy.optimize import curve_fit
from matplotlib.lines import Line2D
from uncertainties import ufloat
import uncertainties.unumpy as unp

from Heating_Analysis import zeta_and_C, u_calc_A, linear, get_Bamp, colors_markers, colors_lines

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 

# paths 
proj_path = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(proj_path)
# put this repo first so contact_correlations.* resolves here, not to the old
# copy in f:\Analysis Scripts\analysis\contact_correlations
if root not in sys.path:
	sys.path.insert(0, root)

# this selects all files that are not excluded e.g. have exclude = 0
files =  [#'2026-12-03_N_e.csv',
        '2026-12-10_N_e.csv']

freq_linestyles = ['-', '--', ':']
freq_markers = ['o', 's', 'v']

############## LOAD DATA ##############
xparam = 'time (ms)'
plotting_params = ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
params_ylabels = ['ToTF', 'T [uK]', 'EF [kHz]', 'N','E [kHz]']
more_plotting = ['asqzeta','C','heating']

dfs = []
for i, file in enumerate(files):
    run = Data(file).data
    run['file'] = file
    dfs.append(run)
dfs = pd.concat(dfs, ignore_index=True)
# dfs = dfs[dfs['time (ms)'] < 120]
dfs = dfs[dfs['freq'] != 0.000005].copy()
# 0 kHz: Vpp does not matter, so lump all Vpps into one run
dfs.loc[dfs['freq'] == 0.0, 'Vpp'] = 1

avg = dfs.groupby(['freq', 'Vpp', xparam])[plotting_params].agg(['mean', 'sem'])
avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]
# sem is NaN for a single shot; treat as zero
avg = avg.fillna({c: 0 for c in avg.columns if c.endswith('_sem')}).reset_index()
avg[['T_mean', 'T_sem']] *= 1e6


############## FITTING ##############
# one row per (freq, Vpp); fit slopes and derived quantities are ufloats
rows = []
for (freq, Vpp), g_avg in avg.groupby(['freq', 'Vpp']):
    g_raw = dfs[(dfs['freq'] == freq) & (dfs['Vpp'] == Vpp)]
    Bamp, e_Bamp = get_Bamp(freq, Vpp, g_raw)
    first = g_avg.sort_values(xparam).iloc[0]
    row = {'file': g_raw['file'].iloc[0],
           'freq': freq, 'Vpp': Vpp,
           'Bamp': Bamp, 'e_Bamp': e_Bamp,
           'EF': first['EFkHz_mean'],  # kHz, at earliest time
           'ToTF': first['ToTF_mean'],
           }
    for p in plotting_params:
        popt, pcov = curve_fit(linear, g_avg[xparam], g_avg[p + '_mean'], p0=[1, 0])
        perr = np.sqrt(np.diag(pcov))
        row[p + '_slope'] = ufloat(popt[0], perr[0])
        row[p + '_int'] = ufloat(popt[1], perr[1])

    E_slope = row['EkHz_slope']
    if freq == 0:
        row['asqzeta'], row['C'] = np.nan, np.nan
        row['heating'] = E_slope
    else:
        row['asqzeta'], row['C'], row['heating'] = zeta_and_C(
            g_raw, E_slope.n, freq, E_slope.s, ufloat(Bamp, e_Bamp))
    rows.append(row)

fits = pd.DataFrame(rows)

############## PLOTTING ##############		
### matplotlib options
plt.rcParams.update({"figure.figsize": [12,6],
                        "legend.fontsize": 16,
                        "font.size": 16,
                        "errorbar.capsize": 0})

# colour by Vpp; index 0 (grey) is reserved for the 0 kHz reference run
unique_Vpps = sorted(fits.loc[fits['freq'] != 0, 'Vpp'].unique())
Vpp_marker_map = {f: colors_markers[i+1] for i, f in enumerate(unique_Vpps)}
Vpp_line_map = {f: colors_lines[i+1] for i, f in enumerate(unique_Vpps)}

def style(freq, Vpp):
    if freq == 0:
        mfc = colors_markers[0]
        return dict(color=colors_lines[0], mfc=mfc,
                    mec=tint_shade_color(mfc, 0.6),
                    marker=freq_markers[0], ls=freq_linestyles[0])
    freqs = sorted(fits.loc[(fits['Vpp'] == Vpp) & (fits['freq'] != 0), 'freq'],
                   reverse=True)
    k = freqs.index(freq)
    mfc = Vpp_marker_map[Vpp]
    return dict(color=Vpp_line_map[Vpp], mfc=mfc,
                mec=tint_shade_color(mfc, 0.6),
                marker=freq_markers[k % len(freq_markers)],
                ls=freq_linestyles[k % len(freq_linestyles)])

fig, axs = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True, sharex=True)
fig, ax_zetaC = plt.subplots(2,2, figsize=(14,8))
axs_flat = axs.flatten()
axs_zetaC_flat = ax_zetaC.flatten()

### time traces and linear fits
legend_handles = []
for _, r in fits.iterrows():
    st = style(r['freq'], r['Vpp'])
    g = avg[(avg['freq'] == r['freq']) & (avg['Vpp'] == r['Vpp'])]
    xx = g[xparam].values
    xs = np.linspace(xx.min(), xx.max(), 100)
    for i, p in enumerate(plotting_params):
        ax = axs_flat[i]
        ax.errorbar(xx, g[p + '_mean'], yerr=g[p + '_sem'], marker=st['marker'],
                    linestyle='', markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'], color=st['color'])
        ax.plot(xs, linear(xs, r[p + '_slope'].n, r[p + '_int'].n),
                marker='', linestyle=st['ls'], color=st['color'])
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Time (ms)")
        ax.set_ylabel(params_ylabels[i])

    if r['freq'] == 0.0:
        label = f"{r['freq']*1000}, EF={r['EF']:.1f}"
    else:
        label = f"{r['freq']*1000:.02f}, {r['Vpp']}, {r['Bamp']:.3f}"
    legend_handles.append(Line2D([], [], marker=st['marker'], linestyle=st['ls'],
        color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
        label=label))

axs.flat[-1].axis("off")
axs.flat[-1].legend(handles=legend_handles, loc="center", handlelength=3,
                    title="Freq (kHz), Vpp (V), Bamp (G)")

### summary: asqzeta, C, heating vs omega/EF
ylabels = [r'$a^2\zeta$','C',r'Heating $\dot{E}$ [EkHz/t]']
mod = fits[fits['freq'] > 0]

xx_all = mod['Bamp']*1e3 # mG
exx = mod['e_Bamp']*1e3

for i, plot in enumerate(more_plotting):
    ax = axs_zetaC_flat[i]
    yy = mod[plot].values
    yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)
    
    for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
        if y > 0:
            st = style(r['freq'], r['Vpp'])
            ax.errorbar(x, y, yerr=ey, xerr = ex, marker=st['marker'], linestyle='',
                        color=st['color'], markerfacecolor=st['mfc'],
                        markeredgecolor=st['mec'])
    ax.set_ylabel(ylabels[i])
    ax.set(xlabel=r'$A$ (mG)')

axs_zetaC_flat.flat[-1].remove()

# fit heating rates to line vs B

zero = fits.loc[fits['freq'] == 0, 'heating']
if not zero.empty:
    y, ey = zero.iloc[0].n, zero.iloc[0].s
    ax_heating = axs_zetaC_flat[more_plotting.index('heating')]
    ax_heating.axhline(y, linestyle='--',
        color=colors_lines[0], label='0 kHz', marker="")
    ax_heating.axhspan(y-ey, y+ey, alpha=0.3, color=colors_lines[0])
    ax_heating.legend()