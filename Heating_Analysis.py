# -*- coding: utf-8 -*-
"""
@author: Chip Lab

Fits heating rates from unitary_expansion_analysis.m output .dat files.
Fit results are compiled and stored as a Dataframe in a pkl file for later 
analysis or plotting, and a xlsx for viewing.

"""
import os
import sys

# preamble
from base_code import dependencies # adds analysis paths to sys.path
from base_code.settings import load_dfs, style, style_fit
from base_code.heating import linear, zeta_and_C, get_Bamp

from data_class import Data
from library import deBroglie, deBroglie_kHz, a97, chi_sq, mK, hbar, h, kB, pi, \
	plt_settings, markers, tintshade, tint_shade_color
from constants import *
from scipy.optimize import curve_fit
from itertools import chain
from matplotlib import cm
from matplotlib.lines import Line2D
from uncertainties import ufloat
from uncertainties import unumpy as unp

colors_markers = ["#B4B4B4","#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE",]
colors_lines = ["#616161","#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#8CEBCE"]
# fit line styles, assigned from highest to lowest Vpp at each frequency
vpp_linestyles = ['-', '--', ':']
vpp_markers = ['o', 's', 'v']

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import pickle

from theory.UFG_analysis import BulkViscTrap, BulkViscUniform
# # field wiggle calibration fit
# from contact_correlations.field_wiggle_calibration import Bamp_from_Vpp 

##############################################
#### add list of files to analyze here #######
################################################

### Functions
def calc_A(B0, T, e_T, Bamp, e_Bamp):
	''' Returns A and e_A '''
	A = deBroglie_kHz(T)/a97(B0-Bamp)
	e_a97 = np.abs(a97(B0-Bamp) - a97(B0-Bamp+e_Bamp)) # assumes symmetric
	e_dB = np.abs(deBroglie(T) - deBroglie(T+e_T)) # same
	e_A = A*np.sqrt((e_a97/a97(B0-Bamp))**2 + (e_dB/deBroglie(T))**2)
	return A, e_A

if __name__ == "__main__":
    
    # paths
    proj_path = os.path.dirname(os.path.realpath(__file__))
    root = os.path.dirname(proj_path)
    # put this repo first so contact_correlations.* resolves here, not to the old
    # copy in f:\Analysis Scripts\analysis\contact_correlations
    if root not in sys.path:
        sys.path.insert(0, root)
    # Unitary Fermi Gas analysis code

    UFG_pkl_filename = 'UFG.pkl'
    UFG_pkl_file = os.path.join(proj_path, 'theory', UFG_pkl_filename)

    ### script options
    plotting = True
    save = False
    select_plotting = False
    Load = False

    # this selects all files that are not excluded e.g. have exclude = 0
    files =  [
        #   '2026-10-30_G_e.csv',
            # '2026-10-30_I_e.csv',
            #   '2026-10-30_K_e.csv',
            #   '2026-11-03_I_e.csv', 
            #   '2026-11-03_F_e.csv',
            # '2026-12-03_N_e.csv',
            # '2026-12-03_O_e.csv',
            # '2026-12-04_C_e.csv',
            # '2026-12-04_D_e.csv'
            '2026-12-15_G_e.csv',
            '2026-12-15_H_e.csv',
            '2026-12-14_O_e.csv',
            '2026-12-14_M_e.csv',
            '2026-12-10_N_e.csv'
            ]
    # freqs = [
    #       .010, .005, .020, 
    #          0.060, 0] #MHz
    # Vpps = [0.5,0.5,0.5] #V 
    #i have now edited the csvs to include freq and vpp that were missing so if re-ran will need to re include that

    ############## LOAD DATA ##############
    xparam = 'time (ms)'
    plotting_params = ['ToTF', 'T', 'EFkHz',
                    #    'meanEtot_kHz',
                    'N', 
                    'EkHz'
                    ]
    params_ylabels = ['ToTF', 'T [uK]', 'EF [kHz]', 'N','E [kHz]']
    more_plotting = ['asqzeta','C','heating']

    dfs = load_dfs(files)

    ############## BACKGROUND HEATING ##############
    # per file: if the file has wiggle == 0 points, fit them to get that file's
    # background heating slope (applies to that file only); every other file
    # uses the static default value
    bg_default = 0.025  # kHz/ms
    bg_by_file = {}
    wcol = next((c for c in dfs.columns if c.lower() == 'wiggle'), None)
    for f in dfs['file'].unique():
        bgdat = dfs[(dfs['file'] == f) & (dfs[wcol] == 0.0)] if wcol is not None else dfs.iloc[0:0]
        if len(bgdat) > 0:
            bgavg = bgdat.groupby(xparam)['EkHz'].mean().reset_index()
            poptbg, _ = curve_fit(linear, bgavg[xparam], bgavg['EkHz'], p0=[1, 0])
            bg_by_file[f] = poptbg[0]
            bg_freqs = ', '.join(f'{fr*1000:g}' for fr in bgdat['freq'].unique())
            # print(f'Background heating {poptbg[0]:.3f} kHz/ms fit from {f} at {bg_freqs} kHz ')
        else:
            bg_by_file[f] = bg_default
    if wcol is not None:
        dfs = dfs[dfs[wcol] != 0.0].copy()
    dfs['bg_heating'] = dfs['file'].map(bg_by_file)

    for bgval, grp in dfs.groupby('bg_heating'):
        label = 'fit' if bgval != bg_default else 'default'
        print(f'Background heating {bgval:.3f} kHz/ms ({label}) subtracted from:')
        for f, fr in grp[['file', 'freq']].drop_duplicates().sort_values(['file', 'freq']).itertuples(index=False):
            print(f'  {f} at {fr*1000:g} kHz')

    ############## AVERAGING ##############
    # one row per (freq, Vpp, time): <param>_mean and <param>_sem columns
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

        bg_heating = g_raw['bg_heating'].mean()  # from the file(s) of this run
        E_slope = row['EkHz_slope'] - bg_heating
        if freq == 0:
            row['asqzeta'], row['C'] = np.nan, np.nan
            row['heating'] = E_slope
        else:
            row['asqzeta'], row['C'], row['heating'], row['asqzeta_calc2'] = zeta_and_C(
                g_raw, E_slope.n, freq, E_slope.s, ufloat(Bamp, e_Bamp))
        rows.append(row)

    fits = pd.DataFrame(rows)

    fits = fits[fits['Bamp'] > 0.03]

    if save == True:
        # ufloats don't export cleanly; split into value/error columns
        fits_out = fits.copy()
        for c in fits.columns:
            if fits[c].map(lambda v: hasattr(v, 'std_dev')).any():
                n = unp.nominal_values(fits[c].values)
                fits_out[c] = n
                fits_out[c + '_err'] = np.where(np.isnan(n), np.nan,
                                                unp.std_devs(fits[c].values))
        fits_out.to_pickle(os.path.join(proj_path, 'heating_fits.pkl'))
        fits_out.to_excel(os.path.join(proj_path, 'heating_fits.xlsx'), index=False)

        ### LOAD THEORY 
    if Load == True:
        # the pkl files were saved when theory/ was still named contact_correlations/,
        # so point the old module name at the new one before unpickling
        import theory, theory.UFG_analysis
        sys.modules['contact_correlations'] = theory
        sys.modules['contact_correlations.UFG_analysis'] = theory.UFG_analysis
        with open(UFG_pkl_file, 'rb') as f:
            BVTs = pickle.load(f)
    else:
        nu_max = 120000
        num = int(nu_max/1e3)
        nus = np.linspace(100,nu_max,num)

        BVT = BulkViscTrap(0.5, 14e3, (130*493*397)**(1/3) , nus, a0=-2.70e-6)

        # BVTs = []

    ############## PLOTTING ##############		
    if plotting == True:
        ### matplotlib options
        plt.rcParams.update({"figure.figsize": [12,6],
                            "legend.fontsize": 16,
                            "font.size": 16,
                            "errorbar.capsize": 0})

        # colour by freq; marker and linestyle by Vpp rank (highest first) within a freq
        unique_freqs = sorted(fits['freq'].unique())
        # index 0 (grey) is reserved for 0 kHz; nonzero freqs start at index 1
        nonzero_freqs = [f for f in unique_freqs if f != 0]
        freq_marker_map = {f: colors_markers[(i + 1) % len(colors_markers)]
                           for i, f in enumerate(nonzero_freqs)}
        freq_line_map = {f: colors_lines[(i + 1) % len(colors_lines)]
                         for i, f in enumerate(nonzero_freqs)}
        freq_marker_map[0] = colors_markers[0]
        freq_line_map[0] = colors_lines[0]
        def style(freq, Vpp):
            Vpps = sorted(fits.loc[fits['freq'] == freq, 'Vpp'], reverse=True)
            k = Vpps.index(Vpp)
            mfc = freq_marker_map[freq]
            return dict(color=freq_line_map[freq], mfc=mfc,
                        mec=tint_shade_color(mfc, 0.6),
                        marker=vpp_markers[k % len(vpp_markers)],
                        ls=vpp_linestyles[k % len(vpp_linestyles)])

        # 2x3 plot grid plus a dedicated narrow column on the right for the legend
        fig = plt.figure(figsize=(16,8), constrained_layout=True)
        gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.6])
        axs = np.empty((2, 3), dtype=object)
        for i in range(2):
            for j in range(3):
                axs[i, j] = fig.add_subplot(gs[i, j], sharex=axs[0, 0] if (i or j) else None)
        ax_leg = fig.add_subplot(gs[:, 3])
        # asqzeta and C on top; heating spans the whole bottom row
        fig2 = plt.figure(figsize=(14,8),constrained_layout=True)
        gs2 = fig2.add_gridspec(2, 2)
        axs_flat = axs.flatten()
        axs_zetaC_flat = [fig2.add_subplot(gs2[0, 0]), fig2.add_subplot(gs2[0, 1]),
                          fig2.add_subplot(gs2[1, :])]
        heating_name = 'Excess heating' if (dfs['bg_heating'] != 0).any() else 'Heating'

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
                label = f"{r['freq']*1000:.02f}, {r['Vpp']}, {r['Bamp']*1e3:.3f}"
            legend_handles.append(Line2D([], [], marker=st['marker'], linestyle=st['ls'],
                color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
                label=label))

        # legend sits beside the whole figure instead of taking up a subplot
        axs.flat[-1].remove()
        ax_leg.axis('off')
        ax_leg.legend(handles=legend_handles, loc="center left", handlelength=3,
                      title="Freq (kHz), Vpp (V), Bamp (mG)")

        ### summary: asqzeta, C, heating vs omega/EF
        ylabels = [r'$a^2\zeta$ [dimless]','C [dimless]',heating_name + r' $\dot{E}$ [EkHz/ms]']
        mod = fits[fits['freq'] > 0]
        xx_all = mod['freq']*1000/mod['EF'] #kHz/kHz
        for i, plot in enumerate(more_plotting):
            ax = axs_zetaC_flat[i]
            yy = mod[plot].values
            yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)
            for (_, r), x, y, ey in zip(mod.iterrows(), xx_all, yy_n, yy_s):
                if y > 0:
                    st = style(r['freq'], r['Vpp'])
                    ax.errorbar(x, y, yerr=ey, marker=st['marker'], linestyle='',
                                color=st['color'], markerfacecolor=st['mfc'],
                                markeredgecolor=st['mec'])
            ax.set_ylabel(ylabels[i])
            ax.set(xlabel=r'$\omega/E_F$')
            if plot == 'asqzeta':
                ax.set_xscale('log')
                ax.set_yscale('log')
                # Drude theory, on the same omega/EF axis as the data
                ax.plot(BVT.nus/BVT.EF, BVT.zetaDrude, ls='-.', marker='', color='grey', 
                        label=f'EF: {BVT.EF/1e3:.0f} kHz, ToTF: {BVT.ToTF}')
                ax.legend()

                # asqzeta_calc2 on the right-hand y axis
                ax2 = ax.twinx()
                yy2 = mod['asqzeta_calc2'].values
                yy2_n, yy2_s = unp.nominal_values(yy2), unp.std_devs(yy2)
                for (_, r), x, y, ey in zip(mod.iterrows(), xx_all, yy2_n, yy2_s):
                    if y > 0:
                        st = style(r['freq'], r['Vpp'])
                        ax2.errorbar(x, y, yerr=ey, marker=st['marker'], linestyle='',
                                     color=st['color'], markerfacecolor='none',
                                     markeredgecolor=st['color'], alpha=0.6)
                ax2.set_yscale('log')
                ax2.set_ylabel(r'slope/A$^2/\hbar/\omega^2$ [(JkHz)$^{-1}]$')

        zero =fits.loc[fits['freq'] == 0, 'heating']
        if not zero.empty:
            y, ey = zero.iloc[0].n, zero.iloc[0].s
            ax_heating = axs_zetaC_flat[more_plotting.index('heating')]
            ax_heating.axhline(y, linestyle='--',
                color=colors_lines[0], label='0 kHz', marker="")
            ax_heating.axhspan(y-ey, y+ey, alpha=0.3, color=colors_lines[0])
            ax_heating.legend()

        fig.tight_layout()