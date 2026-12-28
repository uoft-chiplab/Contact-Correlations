import base_code.dependencies as dependencies
from library import deBroglie_kHz, a97, mK, hbar, h, kB, pi

import numpy as np
import pandas as pd
from uncertainties import ufloat
from uncertainties import unumpy as unp
from scipy.optimize import curve_fit

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from base_code.settings import style

plotting_params = ['ToTF', 'T', 'EFkHz', 'N', 'EkHz']
params_ylabels = ['ToTF', 'T [uK]', 'EF [kHz]', 'N','E [kHz]']
more_plotting = ['asqzeta', 'heating_norm', 'heating']

# fit functions

def linear(x,m,b):
	return m*x + b

def linear_no_offset(x,m):
	return m*x 

def quadratic(x, a):
    return a*x**2

def sat_fit(x,a, x0):
    return a*(1 - np.exp(-x/x0))

def sat_fit_sq(x,a, x0):
    return a*(1 - np.exp(-x**2/x0**2))

### Functions

def u_calc_A(B0, T, Bamp):
	''' Returns A and e_A '''
	A = deBroglie_kHz(T)/a97(B0-Bamp) #[m/m]

	return A

# shitty hard-coded linear fit of C/kFN vs. B field [G]
def calc_Ca(B0, Bamp):
	m = -2.07499885
	b = 420.18726779
	Ca = np.abs(m*Bamp)
	return Ca

def zeta_and_C(run, slope, freq, Bamp):
    # slope, Bamp given as ufloats
    freq = freq*1000 #kHz
    # print(freq)
    run = run.reset_index()
    # print(run)
    therm_data = run[run['time (ms)'] <= 0.1]
    T, EF, N = therm_data[['T', 'EF', 'N']].mean()
    # std is NaN for a single shot; treat as zero uncertainty
    eT, eEF, eN = therm_data[['T', 'EF', 'N']].std().fillna(0)

    EF = ufloat(EF, eEF)
    T = ufloat(T, eT)
    N = ufloat(N, eN)

    EF /= 1000*h #kHz

    TkHz = T*kB/h/1e3 #kHz

    A = u_calc_A(202.148, TkHz, Bamp) 
    # print(A) #around 0.1
    kF = ((2*mK*EF*h*1e3)**0.5)/hbar
    lambda_T = deBroglie_kHz(TkHz)

    heating = slope #[kHz/ms], normalize Bamp by ~linear response limit
    asqzeta_rate = (kF*lambda_T)**2/(9*pi*freq**2)*slope/(A**2) 
    asqzeta_calc2 = (slope*1000*1000) / (A**2 * hbar * (freq*1000)**2)

    pi_factors = 2/9*36*pi*(2*pi)**(3/2) #[dim]
    fandT_factors = (freq/TkHz)**(3/2)/(lambda_T*kF)/(2*pi*freq**2) 
    C_rate = pi_factors*fandT_factors*slope/A**2
    return asqzeta_rate, C_rate, heating, asqzeta_calc2

def get_Bamp(freq, Vpp, run):
    ''' Field amplitude [G] and error from the wiggle calibration table.
        Uses an exact (freq, Vpp) match if present, else scales the first
        entry at that freq linearly in Vpp. '''
    fieldcals = pd.read_csv(r"wiggle_cal\field_cal_summary.csv")
    fieldcals = fieldcals[fieldcals['wiggle_freq'] != 100.0] #drop bad 100 kHz fit
    
    if freq == 0:
        return 0.0, 0.0
    # freq is in MHz, table is in kHz
    Bdat = fieldcals[fieldcals['wiggle_freq'] == freq*1e3]
    if Bdat.empty:
        # no calibration at this freq: use the closest calibrated freq
        cal_freqs = fieldcals['wiggle_freq'].unique()
        nearest = cal_freqs[np.argmin(np.abs(cal_freqs - freq*1e3))]
        if freq == 5/1e3:
            nearest = 2.5
        print(f"B not calibrated at {freq*1e3:g} kHz; using nearest calibrated "
              f"freq {nearest:g} kHz ({abs(nearest - freq*1e3):g} kHz away)")
        Bdat = fieldcals[fieldcals['wiggle_freq'] == nearest]
    if Vpp in Bdat['wiggle_amp'].values:
        cal = Bdat[Bdat['wiggle_amp'] == Vpp].iloc[0]
        return cal['B_amp'], cal['e_B_amp']

    # calculate average Bamp/wiggle_amp
    Bdat = Bdat[Bdat['B_amp']> 5e-3] #bg wiggle amp 
    cal = np.mean(Bdat['B_amp']/Bdat['wiggle_amp'])
    ecal = np.mean(Bdat['e_B_amp']/Bdat['wiggle_amp'])
    # scale = Vpp/cal['wiggle_amp']
    return cal*Vpp, ecal*Vpp # this is not a properly calculated error!!

def avg_df(dfs, params, xparam):
    avg = dfs.groupby([*params, xparam])[plotting_params].agg(['mean', 'sem'])
    avg.columns = [f'{p}_{stat}' for p, stat in avg.columns]
    # sem is NaN for a single shot; treat as zero
    avg = avg.fillna({c: 0 for c in avg.columns if c.endswith('_sem')}).reset_index()
    # convert to uk
    avg[['T_mean', 'T_sem']] *= 1e6

    return avg


def plot_group(ax, g, r, p, st, in_fit, xparam):
    """Draw one parameter's data points and linear fit for one group on ax."""
    marker = dict(marker=st['marker'], markeredgecolor=st['mec'], linestyle='')
    # points used in the fit
    ax.errorbar(g.loc[in_fit, xparam], g.loc[in_fit, p + '_mean'],
                yerr=g.loc[in_fit, p + '_sem'],
                color=st['color'], markerfacecolor=st['mfc'], **marker)
    # points excluded from the fit: same marker, greyed out
    ax.errorbar(g.loc[~in_fit, xparam], g.loc[~in_fit, p + '_mean'],
                yerr=g.loc[~in_fit, p + '_sem'],
                color='w', markerfacecolor='w', alpha=0.5, **marker)
    # linear fit over the full time range
    xs = g[xparam].agg(['min', 'max']).to_numpy()
    ax.plot(xs, linear(xs, r[p + '_slope'].n, r[p + '_int'].n),
            marker='', linestyle=st['ls'], color=st['color'])

def add_side_legend(fig, handles, title, fontsize=14):
    ''' Legend to the right of the plots, for a figure using constrained layout.
        loc='outside right' makes the layout reserve the legend's width, so the
        plots shrink to make room instead of being covered. Columns are added
        until the legend fits the figure height; redone when the window resizes. '''
    legend = None

    def place(event=None):
        nonlocal legend
        for ncols in range(1, 9):
            if legend is not None:
                legend.remove()
            legend = fig.legend(handles=handles, title=title, loc='outside right lower',
                                ncols=ncols, fontsize=fontsize,
                                title_fontsize=fontsize, handlelength=3)
            if legend.get_window_extent().height <= 0.98 * fig.bbox.height:
                break
        if event is not None:
            fig.canvas.draw_idle()

    place()
    fig.canvas.mpl_connect('resize_event', place)

def get_bg_heating(dfs, xparam, bg_default=0.025, bg_N_default=-70):
    ''' Returns (dfs without Wiggle == 0 rows and with bg_heating and bg_Nloss columns, title).
        bg_Nloss is the number slope [1/ms] of the Wiggle == 0 points (bg_N_default if none). '''
    # per file: if the file has Wiggle == 0 points, fit them for that file's background
    # heating slope (applies to that file only); other files use bg_default [kHz/ms]
    wcol = next((c for c in dfs.columns if c.lower() == 'wiggle'), None)
    bg_by_file = {}
    bgN_by_file = {}
    bgerr_by_file = {}   # fit errors on the Wiggle == 0 slopes (0 for defaults)
    bgNerr_by_file = {}
    title_lines = []
    for f in dfs['file'].unique():
        bgdat = dfs[(dfs['file'] == f) & (dfs[wcol] == 0.0)] if wcol is not None else dfs.iloc[0:0]
        if len(bgdat) > 0:
            bgavg = bgdat.groupby(xparam)['EkHz'].mean().reset_index()
            poptbg, pcovbg = curve_fit(linear, bgavg[xparam], bgavg['EkHz'])
            bg_by_file[f] = poptbg[0]
            bgerr_by_file[f] = np.sqrt(pcovbg[0, 0])
            bgN = bgdat.groupby(xparam)['N'].mean().reset_index()
            poptN, pcovN = curve_fit(linear, bgN[xparam], bgN['N'])
            bgN_by_file[f] = poptN[0]
            bgNerr_by_file[f] = np.sqrt(pcovN[0, 0])
            bg_freqs = ', '.join(f'{fr*1000:g}' for fr in bgdat['freq'].unique())
            title_lines.append(f'{poptbg[0]:.3f} kHz/ms fit from {f} at {bg_freqs} kHz')
        else:
            bg_by_file[f] = bg_default
            bgN_by_file[f] = bg_N_default
            bgerr_by_file[f] = bgNerr_by_file[f] = 0.0
            title_lines.append(f'{bg_default} kHz/ms default for {f}')
    if wcol is not None:
        dfs = dfs[dfs[wcol] != 0.0].copy()
    else:
        dfs = dfs.copy()
    dfs['bg_heating'] = dfs['file'].map(bg_by_file)
    dfs['bg_Nloss'] = dfs['file'].map(bgN_by_file)
    dfs['bg_heating_err'] = dfs['file'].map(bgerr_by_file)
    dfs['bg_Nloss_err'] = dfs['file'].map(bgNerr_by_file)
    title = 'Background heating: ' + '\n'.join(title_lines)
    # print(title)
    print('Background heating subtraction:')
    for f, fr in dfs[['file', 'freq']].drop_duplicates().sort_values(['file', 'freq']).itertuples(index=False):
        print(f'  {f} at {fr*1000:g} kHz  (bg {bg_by_file[f]:.3f} kHz/ms)')
    print('Background atom loss subtraction:')
    for f, fr in dfs[['file', 'freq']].drop_duplicates().sort_values(['file', 'freq']).itertuples(index=False):
        print(f'  {f} at {fr*1000:g} kHz  (bg {bgN_by_file[f]:.3f} N/ms)')

    return dfs, title

def bg_time_traces(dfs, xparam, t_fit_max=np.inf):
    ''' Time-trace figure like the one from heating_fit, but for the Wiggle == 0 points
        only, one colour per file, with each file's linear fits. Call on the dfs from
        load_dfs, before get_bg_heating drops those rows. Returns (fig, fits dataframe). '''
    wcol = next((c for c in dfs.columns if c.lower() == 'wiggle'), None)
    bgdfs = dfs[dfs[wcol] == 0.0] if wcol is not None else dfs.iloc[0:0]
    if bgdfs.empty:
        print('No Wiggle == 0 points to plot')
        return None, pd.DataFrame()
    bgavg = avg_df(bgdfs, ['file'], xparam)

    fig = plt.figure(figsize=(17, 9), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 0:3], gs[1, 3:6]]
    axs = []
    for slot in slots[:len(plotting_params)]:
        axs.append(fig.add_subplot(slot, sharex=axs[0] if axs else None))

    rows, handles = [], []
    for i, (f, g) in enumerate(bgavg.groupby('file')):
        g = g.sort_values(xparam)
        in_fit = g[xparam] < t_fit_max
        row = {'file': f}
        for p in plotting_params:
            popt, pcov = curve_fit(linear, g.loc[in_fit, xparam], g.loc[in_fit, p + '_mean'], p0=[1, 0])
            perr = np.sqrt(np.diag(pcov))
            row[p + '_slope'] = ufloat(popt[0], perr[0])
            row[p + '_int'] = ufloat(popt[1], perr[1])
        rows.append(row)

        st = style(i, 0, bg=False)
        for ax, p in zip(axs, plotting_params):
            plot_group(ax, g, row, p, st, in_fit, xparam)
        handles.append(Line2D([], [], marker=st['marker'], linestyle=st['ls'],
            color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
            label=f"{f}: E {row['EkHz_slope'].n:.3f} kHz/ms, N {row['N_slope'].n:.1f}/ms"))

    for ax, ylabel in zip(axs, params_ylabels):
        ax.set_ylabel(ylabel)
        ax.tick_params(labelbottom=True)
        ax.set_xlabel("Time (ms)")
    fig.suptitle('Background (Wiggle = 0) only', fontsize=16)
    add_side_legend(fig, handles, 'File, background slopes')
    return fig, pd.DataFrame(rows)

def heating_fit(dfs, avg, group_cols, xparam, t_fit_max, subtract_bg_heating, bg_default=0.025):
    ''' If dfs already has a 'bg_heating' column (from get_bg_heating), it is used as is. '''
    if subtract_bg_heating:
        if 'bg_heating' in dfs.columns:
            title = 'Background heating subtracted'
        else:
            dfs, title = get_bg_heating(dfs, xparam, bg_default)
    else:
        title ="background heating not subtracted"

    rows = []
    for keys, g_avg in avg.groupby(group_cols):
        key = dict(zip(group_cols, keys))
        g_raw = dfs[(dfs[group_cols] == pd.Series(key)).all(axis=1)]
        if g_raw.empty:  # e.g. background-only points removed from dfs
            continue
        first = g_avg.sort_values(xparam).iloc[0]

        row = {'file': g_raw['file'].iloc[0], **key,
            'EF': first['EFkHz_mean'],                      # kHz, at earliest time
            'ToTF': first['ToTF_mean']}

        g_fit = g_avg[g_avg[xparam] < t_fit_max]
        for p in plotting_params:
            popt, pcov = curve_fit(linear, g_fit[xparam], g_fit[p + '_mean'], p0=[1, 0])
            perr = np.sqrt(np.diag(pcov))
            row[p + '_slope'] = ufloat(popt[0], perr[0])
            row[p + '_int'] = ufloat(popt[1], perr[1])

        E_slope = row['EkHz_slope']
        N_slope = row['N_slope']

        if 'freq' in key:
            freq, Vpp = key['freq'], key['Vpp']
            Bamp, e_Bamp = get_Bamp(freq, Vpp, g_raw)
            row['Bamp'], row['e_Bamp'] = Bamp, e_Bamp

            # atom loss (N slope, background not subtracted), atoms/ms and %/ms of fitted N0
            row['atom_loss'] = N_slope
            row['atom_loss_pct'] = N_slope/row['N_int']*100

            if subtract_bg_heating:
                E_slope = E_slope - g_raw['bg_heating'].mean()
                N_slope = N_slope - g_raw['bg_Nloss'].mean()
            # excess atom loss (background N slope subtracted), atoms/ms and %/ms
            row['excess_atom_loss'] = N_slope
            row['excess_atom_loss_pct'] = N_slope/row['N_int']*100
            row['Nloss'] = row['excess_atom_loss_pct']  # what the summary plot uses

            if freq == 0:
                row['asqzeta'], row['C'], row['heating'], row['asqzeta_calc2'], row['heating_norm'] = np.nan, np.nan, E_slope, np.nan, np.nan  # Bamp = 0, can't normalize
            else:
                row['asqzeta'], row['C'], row['heating'], row['asqzeta_calc2'] = zeta_and_C(
                    g_raw, E_slope, freq, ufloat(Bamp, e_Bamp))
                row['heating_norm'] = E_slope/(ufloat(Bamp, e_Bamp)/0.05)**2
        else:
            row['odt1'] = g_raw['odt1'].iloc[0]
            row['odt2'] = g_raw['odt2'].iloc[0]
            row['heating'] = E_slope

        rows.append(row)

    fits = pd.DataFrame(rows)

    # plot fits
    plot_param = group_cols[0] # freq or odts_added
    if "odt" not in plot_param:
        unique_vals = sorted(fits.loc[fits['freq'] != 0, plot_param].unique())
        legend_title = "Freq (kHz), Vpp (V), Bamp (mG)"
        if len(group_cols) > 1:
            plot_param2 = group_cols[1]
            unique_vals2 = sorted(fits.loc[fits['freq'] != 0, plot_param2].unique())

    else:
        unique_vals = sorted(fits[plot_param].unique())
        legend_title = "EF (kHz), ODT1, ODT2"
        
    # 3 plots on top, 2 wider plots below; the legend is placed by add_side_legend
    # dpi=100 overrides the global 300 (from library), at which the text is too big for
    # the window: constrained_layout then gives up and the legend covers the plots
    fig = plt.figure(figsize=(17, 9), dpi=100, constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    slots = [gs[0, 0:2], gs[0, 2:4], gs[0, 4:6], gs[1, 0:3], gs[1, 3:6]]
    plot_axs = []
    for slot in slots[:len(plotting_params)]:
        plot_axs.append(fig.add_subplot(slot, sharex=plot_axs[0] if plot_axs else None))

    legend_handles = []
    for _, r in fits.iterrows():
        if r[plot_param] == 0:
            st = style(0, 0, bg=True)
            label = f"background, EF = {r['EF']:.1f}"
        else:
            # vary marker/linestyle by Vpp rank (highest first) within a freq
            if len(group_cols) > 1:
                st = style(unique_vals.index(r[plot_param]), unique_vals2.index(r[plot_param2]), bg=False)
            else:
                st = style(unique_vals.index(r[plot_param]), 0, bg=False)
            if "odt" not in plot_param:
                label = f"{r['freq']*1000:.02f}, {r['Vpp']}, {r['Bamp']*1e3:.3f}"
                if plot_param in ('file', 'trap'):  # grouped by it first: say which
                    label = f"{r[plot_param]}: {label}"
            else:
                label = f"{r['EF']:.1f}, {r['odt1']}, {r['odt2']}"
        
        g = avg[avg[group_cols].eq(r[group_cols]).all(axis=1)]
        in_fit = g[xparam] < t_fit_max

        for ax, p in zip(plot_axs, plotting_params):
            plot_group(ax, g, r, p, st, in_fit, xparam)

        legend_handles.append(Line2D([], [], marker=st['marker'], linestyle=st['ls'],
            color=st['color'], markerfacecolor=st['mfc'], markeredgecolor=st['mec'],
            label=label))

    for ax, ylabel in zip(plot_axs, params_ylabels):
        ax.set_ylabel(ylabel)
        ax.tick_params(labelbottom=True)  # sharex hides tick labels on the top row
        ax.set_xlabel("Time (ms)")

    fig.suptitle(title, fontsize=16)
    add_side_legend(fig, legend_handles, legend_title)

    return fits, unique_vals