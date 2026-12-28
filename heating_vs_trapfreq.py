# -*- coding: utf-8 -*-
"""
Heating, a^2 zeta, contact and atom loss at a fixed wiggle frequency for several
trap frequencies (ODT2), using the routines in base_code (as Heating_Analysis.py
does).

Each image is first refit with the trap frequencies of its ODT2 value
(refit_T.py, which runs pythermometry). The refit is cached, and redone when the
run gains shots or the frequencies change.

Each ODT2 value is handed to base_code as its own "file", so background heating
and atom loss come from the Wiggle == 0 shots of the same trap.

<RUN>_heating_vs_trapfreq.csv, saved in the run folder next to the data, has one
row per shot: every image-fit column, plus the results of the fits for that shot's
trap (ufloats as value and _err). Columns ending in _avg are trap averages.

Run cell by cell (# %%) in the VS Code / Spyder interactive window, or as a script.
"""
# %% imports
import json
import os
import subprocess
import sys
from glob import glob



def find_analysis_root():
    """Locate the shared 'analysis' folder, wherever this script or cwd is."""
    # __file__ is not defined in every interactive window
    starts = [globals().get('__file__'), globals().get('__vsc_ipynb_file__'),
              os.path.join(os.getcwd(), '_')]
    for start in filter(None, starts):
        folder = os.path.dirname(os.path.realpath(start))
        while True:  # walk up, checking each folder and its 'analysis' subfolder
            for c in (folder, os.path.join(folder, 'analysis')):
                if os.path.isfile(os.path.join(c, 'unitary_fermi_gas.py')):
                    return c
            if os.path.dirname(folder) == folder:
                break
            folder = os.path.dirname(folder)
    raise FileNotFoundError("could not find the 'analysis' folder; set "
                            "analysis_root by hand")


analysis_root = find_analysis_root()
cc_root = os.path.join(os.path.dirname(analysis_root), 'Contact-Correlations')
sys.path.insert(0, analysis_root)
sys.path.insert(0, cc_root)
os.chdir(cc_root)  # base_code reads wiggle_cal with a relative path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from uncertainties import unumpy as unp

from base_code import dependencies
from base_code.settings import style
from base_code.heating import (get_bg_heating, bg_time_traces, avg_df,
                               heating_fit, more_plotting)

# after base_code: it sets large default fonts when imported
plt.rcParams.update({'legend.fontsize': 12, 'font.size': 12})

# %% settings
RUN = '2026-12-22_C'
data_root = os.path.join(os.path.dirname(os.path.dirname(analysis_root)), 'Data')

# trap frequencies [Hz] at ODT1 = 0.6 V, as {ODT2 voltage: frequency}
wx_of_odt2 = {1.0: 71, 2.11: 110, 4.0: 156}
# wy at 4 V was not measured: extrapolated from the 1 V and 2.11 V points
# assuming wy^2 is linear in ODT2 voltage. Replace with a measurement if taken.
wy_of_odt2 = {1.0: 408, 2.11: 424, 4.0: 450}
WZ = 400

# python with pythermometry's requirements (numba), used to refit the images
FIT_PYTHON = r'C:\Users\coldatoms\anaconda3\envs\thermometry\python.exe'
FORCE_REFIT = False  # True to refit even if the cached refit is up to date

xparam = 'time (ms)'
t_fit_max = np.inf  # ms; points at or after this are plotted but not fit
bg_default = 0.025  # kHz/ms, used for traps without Wiggle == 0 points
group_by = ['file', 'freq', 'Vpp']  # 'file' is the ODT2 value here

# %% load
y, m, d, letter = RUN[0:4], RUN[5:7], RUN[8:10], RUN[-1]
files = glob(f'{data_root}/{y}/{m}*{y}/{d}*{y}/{letter}_*/{RUN}_e.csv')
if not files:
    raise FileNotFoundError(f'no data file for {RUN} under {data_root}')
datfile = files[0]
outdir = os.path.dirname(datfile)  # outputs go next to the run's data
df = pd.read_csv(datfile)
df = df.dropna(subset=['N', 'T']).copy()
df['odt2'] = df['odt2'].round(2)
unknown = sorted(set(df.odt2) - set(wx_of_odt2))
if unknown:
    raise ValueError(f'no trap frequency listed for ODT2 = {unknown}')
print(f'{datfile}\n{len(df)} shots, wiggle frequency '
      f'{sorted(set(df.freq[df.Wiggle == 1]))} MHz')

# %% refit T from the images with each trap's frequencies (~2 s per shot)
freqs = {k: [wx_of_odt2[k], wy_of_odt2[k], WZ] for k in wx_of_odt2}
refit_csv = os.path.join(outdir, f'{RUN}_refit', 'refit.csv')


def cache_is_current():
    if not os.path.isfile(refit_csv):
        return False
    old = pd.read_csv(refit_csv)
    if not set(df.cycle) <= set(old.cycle[old.skip > 0]):
        return False
    used = old[old.skip == 1]
    want = np.array([freqs[round(v, 2)] for v in used.odt2])
    return np.allclose(used[['trap_fx', 'trap_fy', 'trap_fz']], want)


if FORCE_REFIT or not cache_is_current():
    script = os.path.join(cc_root, 'refit_T.py')
    print('refitting images...')
    with subprocess.Popen(
            [FIT_PYTHON, script, os.path.dirname(datfile), refit_csv,
             json.dumps(freqs)], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, errors='replace',
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8',
                 'MPLBACKEND': 'Agg'}) as proc:
        log = []
        for line in proc.stdout:
            log.append(line)
            if line.startswith('[') and 'evaluating' in line:
                print(line.split()[0], end=' ', flush=True)
    print()
    if proc.returncode:
        raise RuntimeError('refit failed:\n' + ''.join(log[-30:]))

T_original = df.set_index('cycle')['T']
df = pd.read_csv(refit_csv)
df = df[df.skip == 1].dropna(subset=['N', 'T']).copy()
df['odt2'] = df['odt2'].round(2)
change = df.set_index('cycle')['T']/T_original - 1
print(f'{len(df)} shots refit; mean change in T from the original fit:')
print(change.groupby(df.set_index('cycle').odt2).mean()
      .map('{:+.1%}'.format).to_string())


# %% load, background, average, fit (base_code)
# same preparation as base_code.settings.load_dfs, applied to the refit data
dfs = df.rename(columns={'Wiggle': 'wiggle'})
dfs.loc[dfs.wiggle == 0, ['freq', 'Vpp']] = 0.0
dfs['file'] = dfs.odt2.map(lambda v: f'ODT2={v:g} V')

bg_fig, bg_fits = bg_time_traces(dfs, xparam, t_fit_max)  # Wiggle == 0 data only
dfs_on, bg_title = get_bg_heating(dfs, xparam, bg_default)
avg = avg_df(dfs_on, group_by, xparam)

fits, _ = heating_fit(dfs_on, avg, group_by, xparam, t_fit_max,
                      subtract_bg_heating=True)
plt.gcf()._suptitle.set_text(bg_title)

# %% table: everything base_code computed, plus the trap and background used
trap_rows = []
for name, g in dfs_on.groupby('file'):
    v = g.odt2.iloc[0]
    barnu = (wx_of_odt2[v]*wy_of_odt2[v]*WZ)**(1/3)
    shots = dfs[dfs.file == name]
    trap_rows.append(dict(
        file=name, run=RUN, odt2=v, wx=wx_of_odt2[v], wy=wy_of_odt2[v], wz=WZ,
        barnu=barnu, shots_on=(shots.wiggle != 0).sum(),
        shots_off=(shots.wiggle == 0).sum(),
        **g[['bg_heating', 'bg_heating_err', 'bg_Nloss', 'bg_Nloss_err']].iloc[0]))
fits = pd.DataFrame(trap_rows).merge(fits, on='file').sort_values('odt2')
fits['omega_over_EF'] = fits.freq*1000/fits.EF  # kHz/kHz

table = fits.copy()
for col in fits.columns:
    if fits[col].map(lambda x: hasattr(x, 'std_dev')).any():
        values = fits[col].to_numpy()
        table[col] = unp.nominal_values(values)
        table.insert(table.columns.get_loc(col) + 1, col + '_err',
                     unp.std_devs(values))

# one row per shot: all image-fit columns, then the results for the shot's trap
shots = pd.read_csv(refit_csv)
shots.insert(0, 'run', RUN)
shots.insert(1, 'trap', shots.odt2.round(2).map(lambda v: f'ODT2={v:g} V'))
per_trap = (table.drop(columns=['run', 'odt2', 'wx', 'wy', 'wz'])  # in shots already
            .rename(columns={'file': 'trap'}))
per_trap = per_trap.rename(columns={c: f'{c}_avg' for c in per_trap.columns
                                    if c != 'trap' and c in shots.columns})
out_csv = os.path.join(outdir, f'{RUN}_heating_vs_trapfreq.csv')
shots.merge(per_trap, on='trap', how='left').to_csv(out_csv, index=False)

show = ['odt2', 'EF', 'ToTF', 'omega_over_EF', 'heating', 'heating_err',
        'asqzeta', 'asqzeta_err', 'C', 'C_err', 'excess_atom_loss_pct',
        'excess_atom_loss_pct_err']
print(table[show].T.to_string(header=False, float_format=lambda v: f'{v:.4g}'))
print('saved', out_csv)

# %% summary plots vs omega/EF
ylabels = {'asqzeta': r'$a^2\zeta$',
           'heating_norm': r'$\dot{E}/(B_{amp}/0.05)^2$ [kHz/ms]',
           'heating': r'excess heating $\dot{E}$ [kHz/ms]',
           'excess_atom_loss_pct': r'excess $\dot{N}/N_0$ [%/ms]'}
assert set(more_plotting) <= set(ylabels)
fig, axs = plt.subplots(2, 2, figsize=(11, 8), dpi=100, constrained_layout=True)
for ax, (col, ylabel) in zip(axs.ravel(), ylabels.items()):
    for i, (_, r) in enumerate(fits.iterrows()):
        st = style(i, 0, bg=False)
        ax.errorbar(r.omega_over_EF, r[col].n, r[col].s, marker=st['marker'],
                    linestyle='', color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'], label=r.file, capsize=2)
    ax.set(xlabel=r'$\omega/E_F$', ylabel=ylabel)

axs[0, 0].legend()
fig.suptitle(f'{RUN}: {fits.freq.iloc[0]*1000:g} kHz, vs trap')
fig.savefig(os.path.join(outdir, f'{RUN}_heating_vs_trapfreq.png'), dpi=150)
plt.show()
