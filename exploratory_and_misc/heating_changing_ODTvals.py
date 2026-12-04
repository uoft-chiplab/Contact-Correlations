# -*- coding: utf-8 -*-
"""
Created on 2026-12-01

@author: coldatoms
"""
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
	plt_settings, colors, markers, tintshade, tint_shade_color
from constants import *
from scipy.optimize import curve_fit
from matplotlib import cm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def Linear(x, m, b):
     return m*x + b

file = "2026-11-30_S_e.csv"

data = Data(file).data

odt1_dfs = {}
freq_dfs = {}
analysis = []

odts = data['odt1'].unique()
freqs = data['frequency'].unique()

for odt in odts:
    odt1_dfs[f"df_{odt}"]  =  data[data['odt1'] == odt]

    for freq in freqs:
        freq_dfs[f"df_{freq}_{odt}"]  =  odt1_dfs[f"df_{odt}"][odt1_dfs[f"df_{odt}"]['frequency'] == freq]
    
        ToTFs_avged_wiggle_time = freq_dfs[f"df_{freq}_{odt}"].groupby("wiggle time")['ToTF'].mean()
        ENoFs_avged_wiggle_time = freq_dfs[f"df_{freq}_{odt}"].groupby("wiggle time")['ENoEF'].mean()

        wx = freq_dfs[f"df_{freq}_{odt}"]['trap_fx'].mean()
        wy = freq_dfs[f"df_{freq}_{odt}"]['trap_fy'].mean()
        wz = freq_dfs[f"df_{freq}_{odt}"]['trap_fz'].mean()
        for wiggle_time in data['wiggle time'].unique():
            params = {"frequency (Mhz)":freq, "odt1 (V)":odt, "wiggle time (ms)":wiggle_time, 
                        "ENoEF":ENoFs_avged_wiggle_time[wiggle_time], 
                      "ToTF":ToTFs_avged_wiggle_time[wiggle_time], "wx":wx, "wy":wy, "wz":wz}
            analysis.append(params)

analysis_df = pd.DataFrame(analysis)

fig, ax = plt.subplots(3,2, figsize=(10,10), sharex=True)
ax = ax.flatten()
for i, odt in enumerate(odts):
    for j, freq in enumerate(freqs):
        temp_df = analysis_df[analysis_df['odt1 (V)'] == odt]
        temp_df2 = temp_df[temp_df['frequency (Mhz)'] == freq]
        trapfreqs = (int(temp_df2['wx'].mean()),int(temp_df2['wy'].mean()),int(temp_df2['wz'].mean()))
        x = temp_df2['wiggle time (ms)']
        ToTFs = temp_df2['ToTF']
        ENoEFs = temp_df2['ENoEF']

        poptToTFs, pcovToTFs = curve_fit(Linear, x, ToTFs)
        poptENoEFs, pcovENoEFs = curve_fit(Linear, x, ENoEFs)
        xs = np.linspace(min(x), max(x), 100)

        ax[i+i+2].plot(xs, Linear(xs, *poptToTFs), color=colors[j], marker='', linestyle='-')

        ax[i+i+2].plot(x,ToTFs, color=colors[j], label=f'Freq: {freq*1000} kHz')
        ax[i+i+2].legend()
        ax[i+i+2].set(ylabel = f'ToTF', title=f'Trap Freqs: {trapfreqs} Hz, ODT1: {odt} V, ODT2: 3.9 V')
       
        ax[i+i+3].plot(x,ENoEFs, color=colors[j])
        ax[i+i+3].plot(xs,Linear(xs, *poptENoEFs), color=colors[j],marker='',ls='-', label=f'Slope: {poptENoEFs[0]:.3f}')
        ax[i+i+3].set(ylabel = f'ENoEF',
                    #    title=f'Trap Freqs: {trapfreqs} Hz, ODT1: {odt} V, ODT2: 3.9 V'
                      )
        ax[i+i+3].legend()

oct30 = Data("2026-10-30_K_e.csv").data
oct30ToTFs = []
oct30ENoEFs = []
oct30times = []
for oct30_wiggle_time in oct30['time (ms)'].unique():
    oct30tempdf = oct30.groupby("time (ms)")['ToTF'].mean()
    oct30tempdfENoEFs = oct30.groupby("time (ms)")['ENoEF'].mean()

    oct30ToTFs.append(oct30tempdf[oct30_wiggle_time])
    oct30ENoEFs.append(oct30tempdfENoEFs[oct30_wiggle_time])
    oct30times.append(oct30_wiggle_time)
    oct30x = oct30times
    oct30yENoEFs = oct30ENoEFs
    oct30y = oct30ToTFs

    oct30wx = int(oct30['wx'].mean()/2/np.pi)
    oct30wy = int(oct30['wy'].mean()/2/np.pi)
    oct30wz = int(oct30['wz'].mean()/2/np.pi)

    oct30trapfreqs = (oct30wx,oct30wy,oct30wz)

ax[0].plot(oct30x,oct30y, color=colors[1], label='Freq: 20 kHz') 
ax[1].plot(oct30x,oct30yENoEFs, color=colors[1])  
ax[0].set(ylabel=f'ToTF', title=f'Trap Freqs: {oct30trapfreqs} Hz, ODT1: 0.6 V, ODT2: 2.4 V')
ax[0].legend()
oct30popt, pcov = curve_fit(Linear, oct30x, oct30y)
oct30popENoEFs, pcov = curve_fit(Linear, oct30x, oct30yENoEFs)
oct30xs = np.linspace(min(oct30x), max(oct30x), 100)
ax[0].plot(oct30xs, Linear(oct30xs,*oct30popt), marker='', ls='-', color=colors[1])
ax[1].plot(oct30xs, Linear(oct30xs,*oct30popENoEFs), marker='', ls='-', color=colors[1],label=f'Slope: {oct30popENoEFs[0]:.3f}')
ax[1].set(ylabel='ENoEF')
ax[1].legend()
ax[4].set(xlabel = f'Wiggle Time (ms)')
ax[5].set(xlabel = f'Wiggle Time (ms)')

fig.suptitle(f'0.5V Amp')

fig.tight_layout()