

import base_code.dependencies as dependencies

import numpy as np
import pandas as pd

from data_class import Data
from library import tint_shade_color
from constants import *

from scipy.integrate import quad
from scipy.special import expit, gamma
from scipy.optimize import brentq

import matplotlib.pyplot as plt

plt.rcParams.update({"figure.figsize": [12,6],
                        "legend.fontsize": 16,
                        "font.size": 16,
                        "errorbar.capsize": 0})

colors_markers = ["#EB8C8C", "#8CE264","#C093B8","#E7B26C","#ADBCDB","#B89BDA","#E8F18E","#8CEBCE","#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE","#8CE264","#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE","#8CE264"]
colors_lines = ["#EB6363","#6FB64E","#EE49D2","#C48028","#7094E2","#8E3CEB","#BFCA44","#55B195","#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#6FB64E","#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#6FB64E"]

bg_color_marker = "#B4B4B4"
bg_color_line = "#616161"
# fit line styles, assigned from highest to lowest Vpp at each frequency
linestyles = ['-', '--', ':']
markers = ['o', 's', 'v', 'd','X','<','>']

fit_color_markers =  ["#5A5077","#9EAFD3","#E1E3E7"]
fit_color_lines =  ["#443964","#738BBD","#C4CBDB"]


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


def load_dfs(files):
    dfs = []
    for i, file in enumerate(files):
        run = Data(file).data
        run['file'] = file
        if file == '2026-12-11_B_e.csv':
            run = run[run['odt2'] != 1.5]
        dfs.append(run)

    dfs = pd.concat(dfs, ignore_index=True)

    if 'freq' in dfs.columns:
        # specify background points and remove points at low frequency
        dfs = dfs[dfs['freq'] != 0.000005].copy()
        # set Vpp and frequency for bg runs to 0

        if ("Wiggle" in dfs.columns):
            dfs = dfs.rename(columns={"Wiggle":"wiggle"})
        if ("bg" in dfs.columns):
            dfs = dfs.rename(columns={"bg":"wiggle"})
        if ("wiggle" in dfs.columns):
            dfs.loc[dfs['wiggle'] == 0, 'freq'] = 0.0
        dfs.loc[dfs['freq'] == 0.0, 'Vpp'] = 0

    # rename ballistic data to have same names as unitary
    if "TFcalc" in dfs.columns:  # unitary output already has these
        dfs = dfs.rename(columns={"Li.ToTF": "ToTF", "Li.nfit": "N"})
        dfs['T'] = dfs['ToTF'] * dfs['TFcalc']  # K; TFcalc is the Fermi temperature
        dfs['EkHz'] = E_over_EF_ideal(dfs['ToTF']) * dfs['EFkHz']

    nanrows = dfs[pd.isna(dfs['N'])]
    if len(nanrows) > 0:
        print(f"{len(nanrows)} NaN fits, dropping")
        print(f"{nanrows[['time (ms)','Vpp']]}")

        # only drop rows with NaN in columns the analysis needs; a full dropna()
        # would delete every row of a file that merely lacks a column (e.g. 'Wiggle')
        # that other files in the concat have
        core = ['time (ms)', 'freq', 'Vpp', 'N', 'ToTF', 'T', 'EFkHz', 'EkHz']
        dfs = dfs.dropna(subset=[c for c in core if c in dfs.columns])

    return dfs

def style(i1, i2, bg):
    # i1, i2 index the markers, accounting for the background offset
    # i2 < 0 indicates to return color styles only
    if bg:
        mfc = bg_color_marker
        return dict(color=bg_color_line, mfc=mfc,
                    mec=tint_shade_color(mfc, 0.6),
                    marker=markers[0], ls=linestyles[0])
    elif (i2 < 0):
        mfc = colors_markers[i1]
        return dict(color=colors_lines[i1], mfc=mfc,
                    mec=tint_shade_color(mfc, 0.6))
    else:
        mfc = colors_markers[i1]
        return dict(color=colors_lines[i1], mfc=mfc,
                    mec=tint_shade_color(mfc, 0.6),
                    marker=markers[i2 % len(markers)],
                    ls=linestyles[i2 % len(linestyles)])

def style_fit(i):
    
    return dict(color=fit_color_markers[i], markerfacecolor=fit_color_markers[i],
                markeredgecolor=tint_shade_color(fit_color_markers[i], 0.6))