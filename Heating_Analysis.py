# -*- coding: utf-8 -*-
"""
@author: Chip Lab

Fits heating rates from unitary_expansion_analysis.m output .dat files.
Fit results are compiled and stored as a Dataframe in a pkl file for later
analysis or plotting, and a xlsx for viewing.

Averaging, background heating, linear fits and the time-trace figure all come
from base_code.heating.
"""
import os
import sys
import pickle

# preamble
from base_code import dependencies # adds analysis paths to sys.path
from base_code.settings import load_dfs, style
from base_code.heating import get_bg_heating, avg_df, heating_fit, more_plotting

from uncertainties import unumpy as unp
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams.update({"legend.fontsize": 16, "font.size": 16})

from theory.UFG_analysis import BulkViscTrap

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
    Load = False

    files =  [
            '2026-12-15_G_e.csv',
            '2026-12-15_H_e.csv',
            '2026-12-14_O_e.csv',
            '2026-12-14_M_e.csv',
            '2026-12-10_N_e.csv',
            '2026-12-18_B_e.csv', 
            '2026-12-18_C_e.csv',
            '2026-12-18_D_e.csv'
            ]

    xparam = 'time (ms)'
    t_fit_max = np.inf  # ms; points at or after this are plotted but not fit
    bg_default = 0.025  # kHz/ms, used for files without Wiggle == 0 points
    group_by = ['freq', 'Vpp']

    ############## LOAD, BACKGROUND, AVERAGE, FIT ##############
    dfs = load_dfs(files)
    dfs, bg_title = get_bg_heating(dfs, xparam, bg_default)
    avg = avg_df(dfs, group_by, xparam)

    fits, unique_freqs = heating_fit(dfs, avg, group_by, xparam, t_fit_max,
                                     subtract_bg_heating=True)
    plt.gcf()._suptitle.set_text(bg_title)  # keeps position and size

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

    ############## SUMMARY PLOTS ##############
    if plotting == True:
        # colour by freq; marker and linestyle by Vpp rank (highest first) within a freq
        def vpp_style(freq, Vpp):
            if freq == 0:
                return style(0, 0, bg=True)
            Vpps = sorted(fits.loc[fits['freq'] == freq, 'Vpp'], reverse=True)
            return style(unique_freqs.index(freq), Vpps.index(Vpp), bg=False)

        def plot_points(ax, xx, yy, **kw):
            ''' errorbar of ufloat array yy at xx, skipping non-positive values '''
            yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)
            for (_, r), x, y, ey in zip(mod.iterrows(), xx, yy_n, yy_s):
                if y > 0:
                    st = vpp_style(r['freq'], r['Vpp'])
                    ax.errorbar(x, y, yerr=ey, marker=st['marker'], linestyle='',
                                color=st['color'], markerfacecolor=kw.get('mfc', st['mfc']),
                                markeredgecolor=kw.get('mec', st['mec']), alpha=kw.get('alpha', 1))

        # asqzeta and C on top; heating spans the whole bottom row
        fig2 = plt.figure(figsize=(14,8), constrained_layout=True)
        gs2 = fig2.add_gridspec(2, 2)
        axs_zetaC_flat = [fig2.add_subplot(gs2[0, 0]), fig2.add_subplot(gs2[0, 1]),
                          fig2.add_subplot(gs2[1, :])]
        heating_name = 'Excess heating' if (dfs['bg_heating'] != 0).any() else 'Heating'

        ### summary: asqzeta, C, heating vs omega/EF
        ylabels = [r'$a^2\zeta$ [dimless]','C [dimless]',heating_name + r' $\dot{E}$ [EkHz/ms]']
        mod = fits[fits['freq'] > 0]
        xx_all = mod['freq']*1000/mod['EF'] #kHz/kHz
        for ax, plot, ylabel in zip(axs_zetaC_flat, more_plotting, ylabels):
            plot_points(ax, xx_all, mod[plot].values)
            ax.set_ylabel(ylabel)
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
                plot_points(ax2, xx_all, mod['asqzeta_calc2'].values, mfc='none', alpha=0.6)
                ax2.set_yscale('log')
                ax2.set_ylabel(r'slope/A$^2/\hbar/\omega^2$ [(JkHz)$^{-1}]$')

        zero = fits.loc[fits['freq'] == 0, 'heating']
        if not zero.empty:
            y, ey = zero.iloc[0].n, zero.iloc[0].s
            ax_heating = axs_zetaC_flat[more_plotting.index('heating')]
            bg = style(0, 0, bg=True)
            ax_heating.axhline(y, linestyle='--', color=bg['color'], label='0 kHz', marker="")
            ax_heating.axhspan(y-ey, y+ey, alpha=0.3, color=bg['color'])
            ax_heating.legend()
