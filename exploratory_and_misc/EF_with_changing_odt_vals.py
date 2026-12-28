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
from data_class import Data
import pandas as pd
# preamble
from uncertainties import unumpy as unp
import numpy as np
import matplotlib.pyplot as plt
colors_markers = ["#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE","#8CE264","#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE","#8CE264","#EB8C8C", "#C093B8","#B89BDA","#ADBCDB","#E7B26C","#E8F18E","#8CEBCE","#8CE264"]
colors_lines = ["#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#6FB64E","#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#6FB64E","#EB6363","#EE49D2","#8E3CEB","#7094E2","#C48028","#BFCA44","#55B195","#6FB64E"]

# after the theory import: that module resets rcParams (font.size 12) when imported
plt.rcParams.update({"legend.fontsize": 16, "font.size": 16})

# paths
proj_path = os.path.dirname(os.path.realpath(__file__))
root = os.path.dirname(proj_path)

if root not in sys.path:
    sys.path.insert(0, root)

files =  [
        '2026-12-21_J_e.csv',
        # '2026-12-15_H_e.csv',
        ]

xparam = 'odt2'
group_by = ['odt1', 'odt2']

dfs = []
plotting_params = ['EFkHz', 'ToTF', 'N']
############## LOAD, BACKGROUND, AVERAGE, FIT ##############
for f in files:
    run = Data(f).data
    dfs.append(run)

dfs = pd.concat(dfs, ignore_index=True)

avg = dfs.groupby('odt2')

fig, ax = plt.subplots(2,2, figsize=(16,10), sharex=True)

ax = ax.flatten()

for odt, g in dfs.groupby('odt2'):
    for i, param in enumerate(plotting_params):
        y = g[param].mean()
        ye = g[param].sem() 

        ax[i].errorbar(odt,y,yerr=ye, color = colors_lines[int(odt)])
        ax[i].set(
            # xlabel = f'ODT2 V on Sequencer',
            ylabel = f'{param}'
        )
ax[2].set( xlabel = f'ODT2 V on Sequencer')
