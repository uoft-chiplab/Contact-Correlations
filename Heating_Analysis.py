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
from base_code.heating import get_bg_heating, bg_time_traces, avg_df, heating_fit, more_plotting

from uncertainties import unumpy as unp
import numpy as np
import matplotlib.pyplot as plt
from theory.UFG_analysis import BulkViscTrap
from matplotlib.lines import Line2D
# after the theory import: that module resets rcParams (font.size 12) when imported
plt.rcParams.update({"legend.fontsize": 16, "font.size": 16})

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
    excess_Nloss = False  # atom loss panel: True = background N slope subtracted, False = raw
    Load = False
    # True: if the data has odt1 and/or odt2 columns, background, fit and plot each
    # unique (odt1, odt2) value separately. No effect on data without those columns.
    split_odt = False

    files =  [
            # '2026-12-15_G_e.csv',
            # '2026-12-15_H_e.csv',
            # '2026-12-14_O_e.csv',
            # '2026-12-14_M_e.csv',
            # '2026-12-10_N_e.csv',
            # '2026-12-18_B_e.csv', 
            # '2026-12-18_C_e.csv',
            # '2026-12-18_D_e.csv', #80, 100, 150, 200, 300, 500, 700, 5, 1000 kHz 
            # '2026-12-21_P_heating_vs_trapfreq.csv', #150kHz 0.4Vpp
            # '2026-12-21_Q_heating_vs_trapfreq.csv', #300kHz 0.4Vpp
            # '2026-12-22_B_e.csv', #200kHz vary Vpp
            # '2026-12-22_C_heating_vs_trapfreq.csv', #700kHz 0.4Vpp
            # '2026-12-22_D_e.csv', #700kHz vary vpp
            '2026-12-23_C_e.csv', #2.5, 5, 10, 30 low EF
            '2026-12-23_G_e.csv', #2.5, 5, 10 low EF higher Vpp
            ]

    xparam = 'time (ms)'
    t_fit_max = np.inf  # ms; points at or after this are plotted but not fit
    bg_default = 0.025  # kHz/ms, used for files without Wiggle == 0 points
    group_by = ['freq', 'Vpp']

    ############## LOAD, BACKGROUND, AVERAGE, FIT ##############
    dfs = load_dfs(files)

    odt_cols = [c for c in ('odt1', 'odt2') if c in dfs.columns] if split_odt else []
    if odt_cols:
        dfs['trap'] = dfs[odt_cols].apply(
            lambda r: ', '.join(f'{c.upper()}={round(r[c], 2):g}' for c in odt_cols
                                if not np.isnan(r[c])) or 'no ODT value', axis=1)
        # base_code takes the background per 'file', so make that per file and trap
        dfs['file'] = dfs['file'].str[:12] + ' ' + dfs['trap']
        group_by = ['trap', *group_by]

    bg_fig, bg_fits = bg_time_traces(dfs, xparam, t_fit_max)  # Wiggle == 0 data only
    dfs, bg_title = get_bg_heating(dfs, xparam, bg_default)
    avg = avg_df(dfs, group_by, xparam)

    fits, _ = heating_fit(dfs, avg, group_by, xparam, t_fit_max,
                                     subtract_bg_heating=True)
    plt.gcf()._suptitle.set_text(bg_title)  # keeps position and size

    fits = fits[(fits['Bamp'] < 0.2) & (fits['Bamp'] > 0.01)]
    unique_freqs = sorted(fits.loc[fits['freq'] != 0, 'freq'].unique())
    traps = sorted(fits['trap'].unique()) if odt_cols else []

    def trap_style(trap, freq):  # colour by trap, marker by freq
        return style(traps.index(trap), unique_freqs.index(freq), bg=False)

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

        BVT = BulkViscTrap(0.45, 11e3, (130*493*397)**(1/3) , nus, a0=-2.70e-6)

    ############## SUMMARY PLOTS ##############
    if plotting == True:
        # colour by freq; marker and linestyle by Vpp rank (highest first) within a freq
        def vpp_style(freq, Vpp):
            if freq == 0:
                return style(0, 0, bg=True)
            Vpps = sorted(fits.loc[fits['freq'] == freq, 'Vpp'], reverse=True)
            return style(unique_freqs.index(freq), Vpps.index(Vpp), bg=False)

        def plot_points(ax, xx, yy, allow_neg=False, file_styles=None, **kw):
            ''' errorbar of ufloat array yy at xx, skipping non-positive values unless allow_neg.
                file_styles {file: style dict} colours points by file instead of by freq
                (marker still by Vpp rank). '''
            yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)
            for (_, r), x, y, ey in zip(mod.iterrows(), xx, yy_n, yy_s):
                if allow_neg or y > 0:
                    st = (trap_style(r['trap'], r['freq']) if odt_cols
                          else vpp_style(r['freq'], r['Vpp']))
                    if file_styles is not None:
                        st = {**st, **{k: file_styles[r['file']][k] for k in ('color', 'mfc', 'mec')}}
                    ax.errorbar(x, y, yerr=ey, marker=kw.get('marker', st['marker']), linestyle='',
                                color=st['color'], markerfacecolor=kw.get('mfc', st['mfc']),
                                markeredgecolor=kw.get('mec', st['mec']), alpha=kw.get('alpha', 1))

        # asqzeta and C on top; heating spans the whole bottom row
        fig2 = plt.figure(figsize=(16,11), constrained_layout=True)
        gs2 = fig2.add_gridspec(2, 2)
        axs_zetaC_flat = [fig2.add_subplot(gs2[0, 0]), fig2.add_subplot(gs2[0, 1]),
                          fig2.add_subplot(gs2[1, 0])]
        ax_Nloss = fig2.add_subplot(gs2[1, 1])
        heating_name = 'Excess heating' if (dfs['bg_heating'] != 0).any() else 'Heating'

        ### summary: asqzeta, C, heating vs omega/EF
        ylabels = [r'$a^2\zeta$ [dimless]',heating_name + r' $\dot{E}/(Bamp/0.05)^2$ [EkHz/ms]',heating_name + r' $\dot{E}$ [EkHz/ms]']
        mod = fits[fits['freq'] > 0.001]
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
                def linear_3o2_slope(x):
                    A = 0.02
                    return A*x**(-3/2)
                xs = np.linspace(1, 70, 100)

                
                ax.plot(xs,linear_3o2_slope(xs), ls='--', marker='', color='grey', label=r'$\omega^{-3/2}$')

                ax.legend()

                # asqzeta_calc2 on the right-hand y axis
                ax2 = ax.twinx()
                plot_points(ax2, xx_all, mod['asqzeta_calc2'].values, mfc='none', marker="s", alpha=0)
                ax2.set_yscale('log')
                ax2.set_ylabel(r'slope/A$^2/\hbar/\omega^2$ [(JkHz)$^{-1}]$')
            elif plot == 'heating_norm':
                ax.set_xscale('log')
                ax.set_yscale('log')

                # one entry per (freq, Vpp), styled like its points. With split_odt the
                # marker means freq instead, and the heating panel's legend covers that
                if not odt_cols:
                    pairs = mod[['freq', 'Vpp']].drop_duplicates().sort_values(['freq', 'Vpp'])
                    handles = [Line2D([], [], linestyle='', marker=st['marker'], color=st['color'],
                                      markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
                                      label=f'{f*1000:g} kHz, {V:g} Vpp')
                               for f, V in pairs.itertuples(index=False)
                               for st in [vpp_style(f, V)]]
                    ax.legend(handles=handles, fontsize=11, ncol=2)

        if odt_cols:
            handles = [plt.Line2D([], [], linestyle='', marker=st['marker'], color=st['color'],
                                  markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
                                  label=f'{t}, {f*1000:g} kHz')
                       for t, f in mod[['trap', 'freq']].drop_duplicates()
                                      .sort_values(['trap', 'freq']).itertuples(index=False)
                       for st in [trap_style(t, f)]]
            axs_zetaC_flat[more_plotting.index('heating')].legend(handles=handles, fontsize=12)

        ### excess number loss (slope of N fit minus background N slope) vs omega/EF
        # the plotted column and the labels follow whether a background N slope was subtracted
        Nloss_name = 'Excess ' if excess_Nloss else ''
        Nloss_col = 'excess_atom_loss_pct' if excess_Nloss else 'atom_loss_pct'
        # colour by file, matching the background lines/bands below
        # files without Wiggle == 0 points (default background, no fit error) share one colour
        default_files = [f for f in mod['file'].unique()
                         if dfs.loc[dfs['file'] == f, 'bg_Nloss_err'].iloc[0] == 0]
        fit_files = [f for f in mod['file'].unique() if f not in default_files]
        file_styles = {f: style(i, -1, bg=False) for i, f in enumerate(fit_files)}
        file_styles.update({f: style(0, 0, bg=True) for f in default_files})
        if odt_cols:  # same colour per trap as the other panels
            file_styles = {r['file']: trap_style(r['trap'], r['freq']) for _, r in mod.iterrows()}
        plot_points(ax_Nloss, mod['freq']*1000, mod[Nloss_col].values, allow_neg=True,
                    file_styles=file_styles)
        ax_Nloss.set_xscale('log')
        ax_Nloss.set_ylabel(Nloss_name + r'atom loss $\dot{N}/N_0$ [%/ms]')
        ax_Nloss.set(xlabel=r'$\omega$')

        # right-hand y axis: the same data as absolute excess atom loss [atoms/ms],
        # scaled with the mean fitted initial number
        N0_mean = mod['N_int'].apply(lambda v: v.n).mean()
        ax_Nloss_abs = ax_Nloss.secondary_yaxis(
            'right', functions=(lambda y: y*N0_mean/100, lambda y: y*100/N0_mean))
        ax_Nloss_abs.set_ylabel(Nloss_name + r'atom loss $\dot{N}$ [atoms/ms]')

        # background atom loss of each file: light line with a shaded +/- fit error band.
        # Raw mode: drawn at the file's background loss (in %/ms of that file's N0).
        # Excess mode: that background is already subtracted, so it is drawn at 0
        # (the band width is still that file's fit error); the legend gives the level.
        for i, f in enumerate(mod['file'].unique()):
            fdf = dfs[dfs['file'] == f]
            N0_f = mod.loc[mod['file'] == f, 'N_int'].apply(lambda v: v.n).mean()
            lvl = fdf['bg_Nloss'].iloc[0]/N0_f*100     # %/ms
            err = fdf['bg_Nloss_err'].iloc[0]/N0_f*100
            y0 = 0 if excess_Nloss else lvl
            col = file_styles[f]['color']
            # default-background files share a colour and one legend entry
            if f in default_files:
                label = f'{fdf["bg_Nloss"].iloc[0]:.0f} (default)' if f == default_files[0] else None
            else:
                label = f'{fdf["bg_Nloss"].iloc[0]:.0f}'
            ax_Nloss.axhline(y0, color=col, ls='--', lw=1.5, alpha=0.6, marker='', label=label)
            if err > 0:
                ax_Nloss.axhspan(y0-err, y0+err, color=col, alpha=0.15, lw=0)
        # ax_Nloss.legend(title='Bg loss [atoms/ms]',fontsize=14, title_fontsize=13, loc='upper left')