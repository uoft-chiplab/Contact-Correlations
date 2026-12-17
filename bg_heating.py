"""
plot heating rate vs B wiggle amplitude
"""

# preamble
from matplotlib.ticker import LogLocator, StrMethodFormatter, NullFormatter
import os
import sys
# Analysis Scripts/
root = os.path.dirname(os.path.dirname(os.getcwd()))

# Fast-Modulation-Contact-Correlation-Project\analysis
analysis_folder = 'f:\\Analysis Scripts\\analysis'
if analysis_folder not in sys.path:
	sys.path.append(analysis_folder)

from data_class import Data
from library import tint_shade_color
from constants import *
from scipy.optimize import curve_fit, brentq
from scipy.integrate import quad
from scipy.special import expit, gamma
from matplotlib.lines import Line2D
from uncertainties import ufloat
import uncertainties.unumpy as unp

from Heating_Analysis import zeta_and_C, linear, get_Bamp, colors_markers, colors_lines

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
        '2026-12-11_B_e.csv',
        '2026-12-11_C_e.csv',
        # '2026-12-11_G_e.csv'
        # '2026-12-14_N_e.csv'
        ]

freq_linestyles = ['-', '--', ':']
freq_markers = ['o', 's', 'v']

############## BALLISTIC -> UNITARY COLUMNS ##############
def E_over_EF_ideal(ToTF):
    """E/(N EF) of a harmonically trapped ideal Fermi gas (one spin state).
    T/TF = (6 F3)^(-1/3) and E/(N EF) = 3 (T/TF) F4/F3, where F_s = -Li_s(-z)."""
    def F(s, lnz):
        return quad(lambda x: x**(s-1) * expit(lnz - x), 0, max(lnz, 0) + 50)[0] / gamma(s)

    def one(t):
        if not np.isfinite(t) or t <= 0:
            return np.nan
        lnz = brentq(lambda u: (6*F(3, u))**(-1/3) - t, -30, 2/t + 30)
        return 3*t*F(4, lnz)/F(3, lnz)

    return np.array([one(t) for t in np.atleast_1d(ToTF)])

def add_ballistic_columns(df):
    """Give ballistic-fit output the T, ToTF, N and EkHz columns of the unitary fit.
    EkHz is the energy per particle, E/N = (E/EF)*EF, using the ideal-gas EoS,
    so only valid for a non-interacting cloud."""
    if "TFcalc" not in df:  # unitary output already has these
        return df
    df = df.rename(columns={"Li.ToTF": "ToTF", "Li.nfit": "N"})
    df['T'] = df['ToTF'] * df['TFcalc']  # K; TFcalc is the Fermi temperature
    df['EkHz'] = E_over_EF_ideal(df['ToTF']) * df['EFkHz']
    return df

############## LOAD DATA ##############
xparam = 'time (ms)'

dfs = []
for i, file in enumerate(files):
    run = Data(file).data
    run['file'] = file
    if file == '2026-12-11_B_e.csv':
         run = run[run['odt2'] != 1.5]
    dfs.append(add_ballistic_columns(run))
dfs = pd.concat(dfs, ignore_index=True)

plotting_params =  ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
params_ylabels= ['ToTF', 'T [uK]', 'EF [kHz]', 'N', 'E [kHz]']
more_plotting = ['asqzeta', 'C', 'heating']


t_fit_max = 100 # ms; points at or after this are plotted but not fit

dfs['odts_added'] = dfs['odt1']+dfs['odt2']

avg = dfs.groupby(['odts_added', xparam])[plotting_params].agg(['mean', 'sem'])
avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]
# sem is NaN for a single shot; treat as zero
avg = avg.fillna({c: 0 for c in avg.columns if c.endswith('_sem')}).reset_index()
avg[['T_mean', 'T_sem']] *= 1e6


############## FITTING ##############
# one row per (freq, Vpp); fit slopes and derived quantities are ufloats
rows = []
for (odts_added), g_avg in avg.groupby(['odts_added']):
    first = g_avg.sort_values(xparam).iloc[0]
    row = {'file': dfs['file'].iloc[0],
           'EF': first['EFkHz_mean'],  # kHz, at earliest time
           'ToTF': first['ToTF_mean'],
           'odts_added': odts_added[0], 
           'odt1': dfs[dfs['odts_added']==odts_added]['odt1'].iloc[0], 'odt2': dfs[dfs['odts_added']==odts_added]['odt2'].iloc[0]
           }

    g_fit = g_avg[g_avg[xparam] < t_fit_max]
    for p in plotting_params:
        popt, pcov = curve_fit(linear, g_fit[xparam], g_fit[p + '_mean'], p0=[1, 0])
        perr = np.sqrt(np.diag(pcov))
        row[p + '_slope'] = ufloat(popt[0], perr[0])
        row[p + '_int'] = ufloat(popt[1], perr[1])

    E_slope = row['EkHz_slope']
    row['heating'] = E_slope

    rows.append(row)  

fits = pd.DataFrame(rows)

############## PLOTTING ##############		
### matplotlib options
plt.rcParams.update({"figure.figsize": [12,6],
                        "legend.fontsize": 16,
                        "font.size": 16,
                        "errorbar.capsize": 0})

unique_odt1s = sorted(fits['odts_added'].unique())
odt1_line_map = {f: colors_lines[i+1] for i, f in enumerate(unique_odt1s)}

def style(odt1):
    mfc = odt1_line_map[odt1]
    return dict(
                color=odt1_line_map[odt1], mfc=mfc,
                mec=tint_shade_color(mfc, 0.6)
                )

fig, axs = plt.subplots(2, 3, figsize=(14, 8), constrained_layout=True, sharex=True)
axs_flat = axs.flatten()


### time traces and linear fits
legend_handles = []
for _, r in fits.iterrows():
    st = style(r['odts_added'])
    g = avg[(avg['odts_added'] == r['odts_added']) ]#& (avg['Vpp'] == r['Vpp'])]
    in_fit = g[xparam] < t_fit_max
    g_in, g_out = g[in_fit], g[~in_fit]
    if len(g_out):
        xs = np.linspace(g_in[xparam].min(), g_out[xparam].max(), 2)
    else:
        xs = np.linspace(g_in[xparam].min(), g_in[xparam].max(), 2)
    for i, p in enumerate(plotting_params):
        ax = axs_flat[i]
        # points used in the fit
        ax.errorbar(g_in[xparam], g_in[p + '_mean'], yerr=g_in[p + '_sem'],
                    linestyle='', markerfacecolor=st['color'],
                    markeredgecolor=st['color'], color=st['color'])
        ax.errorbar(g_out[xparam], g_out[p + '_mean'], yerr=g_out[p + '_sem'],
                    linestyle='', markerfacecolor='w',
                    markeredgecolor=st['mec'], color='w', alpha=0.5)

        ax.plot(xs, linear(xs, r[p + '_slope'].n, r[p + '_int'].n),
                marker='', 
                linestyle='-', 
                color=st['color'])

        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Time (ms)")
        ax.set_ylabel(params_ylabels[i])

    label = f"{r['EF']:.1f}, {r['odt1']}, {r['odt2']}"
    legend_handles.append(Line2D([], [], 
        color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
        label=label))

axs.flat[-1].axis("off")
axs.flat[-1].legend(handles=legend_handles, loc="center", handlelength=3,
                    title="EF (kHz), ODT1, ODT2"
                    )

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
    st = style(r['odts_added'])
    axs_zetaC_flat[0].errorbar(x, y, yerr=ey, xerr = ex, linestyle='',
                color=st['color'], markerfacecolor=st['mfc'],
                markeredgecolor=st['mec'],
                 label=f'EF: {r['EFkHz_int'].n:.2f}$\pm${r['EFkHz_int'].s:.2f} kHz'
)

yy = mod['N_slope'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    st = style(r['odts_added'])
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
    ax_loglog.plot(xs, np.exp(linear(np.log(xs), *popt)), marker='', linestyle='-', color='k',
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

## plot heating vs time
def style(i):
    i += 1
    mfc = colors_markers[i]
    return dict(color=colors_lines[i], mfc=mfc, mec=tint_shade_color(mfc, 0.6))

df = add_ballistic_columns(Data('2026-12-11_F_e.csv').data)

avg = df.groupby(['time (ms)'])[plotting_params].agg(['mean', 'sem'])
avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]

fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

popts, __ = curve_fit(linear, avg.index, avg['EkHz_mean'])

axs[0].errorbar(avg.index, avg['EkHz_mean'], yerr = avg['EkHz_sem'], ls="", **style(1))
axs[0].plot(avg.index, linear(avg.index, *popts), ls="-", marker="", **style(1))
axs[1].errorbar(avg.index, avg['EFkHz_mean'], yerr = avg['EFkHz_sem'], ls="", **style(1))
axN = axs[1].twinx()
axN.errorbar(avg.index, avg['N_mean'], yerr = avg['N_sem'], ls="", **style(3))
axN.set_ylabel("N", color=style(3)['mec'])
axs[1].set_ylabel("$E_F$ [kHz]", color=style(1)['mec'])
axN.tick_params(axis='y', colors=style(3)['mec'])
axs[1].tick_params(axis='y', colors=style(1)['mec'])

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
axs[2].errorbar(avg.index[3:], dEs, yerr=edEs, ls="", **style(1))

axs[0].set_ylabel("E [kHz]")
axs[2].set_ylabel("$\dot{E}$ [kHz/ms]")
axs[2].set_xlabel("time [ms]")