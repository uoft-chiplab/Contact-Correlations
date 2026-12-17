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
from library import tint_shade_color
from constants import *
from scipy.optimize import curve_fit, brentq
from matplotlib.lines import Line2D
from scipy.integrate import quad
from scipy.special import expit, gamma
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
        # '2026-12-10_N_e.csv',
        '2026-12-17_D_e.csv'
        ]

fnames = [f[:-6] for f in files] # remove file extension
figname = "_".join(fnames)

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


freq_linestyles = ['-', '--', ':']
freq_markers = ['o', 's', 'v']

fit_color_markers =  ["#5A5077","#9EAFD3"]
fit_color_lines =  ["#443964","#738BBD","#C4CBDB"]

def quadratic(x, a):
    return a*x**2
def linear_no_offset(x,m):
	return m*x
def sat_fit(x,a, x0):
    return a*(1 - np.exp(-x**2/x0**2))

############## LOAD DATA ##############
xparam = 'time (ms)'
plotting_params = ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
params_ylabels = ['ToTF', 'T [uK]', 'EF [kHz]', 'N','E [kHz]']
more_plotting = ['asqzeta','C','heating']

dfs = []
for i, file in enumerate(files):
    run = Data(file).data
    run['file'] = file
    if "Li.ToTF" in run.columns:
        run = add_ballistic_columns(run)   
    dfs.append(run)
    # if file == '2026-12-15_D_e.csv':
    #      run = run[run['odt2'] != 1.5]
dfs = pd.concat(dfs, ignore_index=True)
nanrows = dfs[pd.isna(dfs['N'])]
print(f"{len(nanrows)} NaN fits, dropping")
print(f"{nanrows[['time (ms)','Vpp']]}")
dfs.dropna(inplace=True)

t_fit_max = 180  # ms; points at or after this are plotted but not fit
dfs = dfs[dfs['freq'] != 0.000005].copy()
# 0 kHz: Vpp does not matter, so lump all Vpps into one run
dfs.loc[dfs['freq'] == 0.0, 'Vpp'] = 1

# per file: if the file has Wiggle == 0 points, fit them for that file's background
# heating slope (applies to that file only); other files use the static default
bg_default = 0#0.025  # kHz/ms
bg_by_file = {}
title_lines = []
for f in dfs['file'].unique():
    bgdat = dfs[(dfs['file'] == f) & (dfs['Wiggle'] == 0.0)] if 'Wiggle' in dfs.columns else dfs.iloc[0:0]
    if len(bgdat) > 0:
        bgavg = bgdat.groupby(xparam)['EkHz'].mean().reset_index()
        poptbg, _ = curve_fit(linear, bgavg[xparam], bgavg['EkHz'])
        bg_by_file[f] = poptbg[0]
        bg_freqs = ', '.join(f'{fr*1000:g}' for fr in bgdat['freq'].unique())
        title_lines.append(f'{poptbg[0]:.3f} kHz/ms fit from {f} at {bg_freqs} kHz')
    else:
        bg_by_file[f] = bg_default
        title_lines.append(f'{bg_default} kHz/ms default for {f}')
if 'Wiggle' in dfs.columns:
    dfs = dfs[dfs['Wiggle'] != 0.0].copy()
dfs['bg_heating'] = dfs['file'].map(bg_by_file)
title = 'Background heating: ' + '; '.join(title_lines)
print(title)
print('Subtracted from:')
for f, fr in dfs[['file', 'freq']].drop_duplicates().sort_values(['file', 'freq']).itertuples(index=False):
    print(f'  {f} at {fr*1000:g} kHz  (bg {bg_by_file[f]:.3f} kHz/ms)')

avg = dfs.groupby(['freq', 'Vpp', xparam])[plotting_params].agg(['mean', 'sem'])
avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]
# sem is NaN for a single shot; treat as zero
avg = avg.fillna({c: 0 for c in avg.columns if c.endswith('_sem')}).reset_index()
avg[['T_mean', 'T_sem']] *= 1e6

yname = 'heating_subtracted'

############## FITTING ##############
# one row per (freq, Vpp); fit slopes and derived quantities are ufloats
rows = []

for (freq, Vpp), g_avg in avg.groupby(['freq', 'Vpp']):
    g_raw = dfs[(dfs['freq'] == freq) & (dfs['Vpp'] == Vpp)]
    # print(freq)
    Bamp, e_Bamp = get_Bamp(freq, Vpp, g_raw)
    first = g_avg.sort_values(xparam).iloc[0]
    row = {'file': g_raw['file'].iloc[0],
           'freq': freq, 'Vpp': Vpp,
           'Bamp': Bamp, 'e_Bamp': e_Bamp,
           'EF': first['EFkHz_mean'],  # kHz, at earliest time
           'ToTF': first['ToTF_mean'],
           }
    g_fit = g_avg[g_avg[xparam] < t_fit_max]
    for p in plotting_params:
        popt, pcov = curve_fit(linear, g_fit[xparam], g_fit[p + '_mean'], p0=[1, 0])
        perr = np.sqrt(np.diag(pcov))
        row[p + '_slope'] = ufloat(popt[0], perr[0])
        row[p + '_int'] = ufloat(popt[1], perr[1])

    if yname == 'heating_subtracted':
        E_slope = row['EkHz_slope'] - g_raw['bg_heating'].mean()
        # print(E_slope.n)
    else:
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
axs_flat = axs.flatten()


### time traces and linear fits
legend_handles = []
for _, r in fits.iterrows():
    st = style(r['freq'], r['Vpp'])
    g = avg[(avg['freq'] == r['freq']) & (avg['Vpp'] == r['Vpp'])]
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
                    marker=st['marker'], linestyle='', markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'], color=st['color'])
        # points excluded from the fit: same marker, greyed out
        ax.errorbar(g_out[xparam], g_out[p + '_mean'], yerr=g_out[p + '_sem'],
                    marker=st['marker'], linestyle='', markerfacecolor='w',
                    markeredgecolor=st['mec'], color='w', alpha=0.5)

        ax.plot(xs, linear(xs, r[p + '_slope'].n, r[p + '_int'].n),
                marker='', linestyle=st['ls'], color=st['color'])
        
        if ax.get_subplotspec().is_last_row():
            ax.set_xlabel("Time (ms)")
        ax.set_ylabel(params_ylabels[i])

    if r['freq'] == 0.0:
        label = f"{r['freq']*1000}, EF={r['EF']:.1f}"
    else:
        label = f"{r['freq']*1000:.02f}, {r['Vpp']}, {r['Bamp']*1e3:.3f}"
    legend_handles.append(Line2D([], [], marker=st['marker'], linestyle=st['ls'],
        color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
        label=label))

axs.flat[-1].axis("off")
axs.flat[-1].legend(handles=legend_handles, loc="center", handlelength=3,
                    title="Freq (kHz), Vpp (V), Bamp (mG)")

### summary: asqzeta, C, heating vs omega/EF
fig, ax_zetaC = plt.subplots(3, 1, figsize=(10,10), sharex=True)
axs_zetaC_flat = ax_zetaC.flatten()


mod = fits[(fits['freq'] > 0)]

fitmod = fits[(fits['freq'] > 0) & (fits['Vpp'] < 2.5)]
xxfit = fitmod['Bamp']**2
yyfit, yyfit_n = unp.nominal_values(fitmod['heating'].values), unp.std_devs(fitmod['heating'].values)

xx_all = mod['Bamp']**2 # mG
exx = mod['e_Bamp']**2

yy = mod['heating'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

# fit to line
popts, perr = curve_fit(linear_no_offset, xxfit, yyfit)
poptsq, perrq = curve_fit(quadratic, xx_all, yy_n, p0=[1e4])
poptsat, perrsat = curve_fit(sat_fit, xx_all, yy_n, p0=[1, 1])

axs_zetaC_flat[1].axhline(0, ls=":", color="gray", marker="")

xx_plot = np.linspace(np.min(xx_all), np.max(xx_all), 100)

axs_zetaC_flat[0].plot(xx_plot, quadratic(xx_plot, *poptsq), ls="--", marker="", color=fit_color_lines[1], label="quadratic")
axs_zetaC_flat[0].plot(xxfit, linear_no_offset(xxfit, *popts), ls="-", marker="", color=fit_color_lines[0], label="linear")
axs_zetaC_flat[0].plot(xx_plot, sat_fit(xx_plot, *poptsat), ls="-.", marker="", color=fit_color_lines[2], label=r"$a(1-\exp^{(-x^2/xo^2)})$")

# axs_zetaC_flat[1].axhline(0, ls="--", color="darkslateblue", marker="")

for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    if y > 0:
        st = style(r['freq'], r['Vpp'])
        axs_zetaC_flat[0].errorbar(x, y, yerr=ey, xerr = ex, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'])
        
axs_zetaC_flat[1].errorbar(xx_all, yy_n - linear_no_offset(xx_all, *popts), yerr=yy_s, xerr = exx, marker='o', linestyle='',
            color=fit_color_markers[0], markerfacecolor=fit_color_markers[0],
            markeredgecolor=tint_shade_color(fit_color_markers[0], 0.6))

axs_zetaC_flat[1].errorbar(xx_all, yy_n - quadratic(xx_all, *poptsq), yerr=yy_s, xerr = exx, marker='o', linestyle='',
            color=fit_color_markers[1], markerfacecolor=fit_color_markers[1],
            markeredgecolor=tint_shade_color(fit_color_markers[1], 0.6))

# mod = mod[mod['Vpp'] > 0.2]

yy = mod['asqzeta'].values

yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    if y > 0:
        st = style(r['freq'], r['Vpp'])
        axs_zetaC_flat[2].errorbar(x, y, yerr=ey, xerr = ex, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'])

axs_zetaC_flat[0].legend()
if yname == 'heating_subtracted':
     axs_zetaC_flat[0].set_ylabel(r'Excess Heating $\dot{E}$ [kHz/ms]')
else:
    axs_zetaC_flat[0].set_ylabel(r'Heating $\dot{E}$ [kHz/ms]')
axs_zetaC_flat[1].set_ylabel(r'$\dot{E}$ Residuals [kHz/ms]')
axs_zetaC_flat[2].set_ylabel(r'$a^2\zeta$')

axs_zetaC_flat[2].set(xlabel=r'$A^2$ (G)$^2$')

fig.suptitle(title)
fig.tight_layout()

plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/linear_resp_{figname}_fits.pdf")
# fit heating rates to line vs B

zero = fits.loc[fits['freq'] == 0, 'heating']
if not zero.empty:
    y, ey = zero.iloc[0].n, zero.iloc[0].s
    ax_heating = axs_zetaC_flat[more_plotting.index('heating')]
    ax_heating.axhline(y, linestyle='--',
        color=colors_lines[0], label='0 kHz', marker="")
    ax_heating.axhspan(y-ey, y+ey, alpha=0.3, color=colors_lines[0])
    ax_heating.legend()


plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/linear_resp_{figname}.pdf")