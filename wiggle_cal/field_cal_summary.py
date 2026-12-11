# -*- coding: utf-8 -*-
"""
field_wiggle.py
2023-11-14
@author: Chip Lab

Analysis field wiggle scans where the frequency of transfer is 
varied, and the delay time is varied. Files are organized by
delay time due to how MatLab outputs the .dat files.
"""
import sys
module_folder = 'f:\\Analysis Scripts\\analysis'
if module_folder not in sys.path:
	sys.path.insert(0, 'f:\\Analysis Scripts\\analysis')
from data_class import Data
from fit_functions import sinc2, parabola, FixedSin
from scipy.optimize import curve_fit
from library import *
from tabulate import tabulate

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import re
import os
import seaborn as sns

df_summ = pd.read_csv('field_cal_summary.csv')

plt.rcParams["font.size"] = 18

# heatmap_data = df_summ.pivot(index='wiggle_amp', columns='wiggle_freq', values='B_amp')
# heatmap_data = heatmap_data.sort_index(ascending=False)
heatmap_data = df_summ.pivot_table(
    index='wiggle_amp', 
    columns='wiggle_freq', 
    values='B_amp', 
    aggfunc='mean'  # You can also use 'first', 'max', or 'median'
)

plt.figure(figsize=(15, 10))
ax = sns.heatmap(
    heatmap_data,
    annot_kws={"size": 18},
    annot=True,      # Show data values inside cells
    fmt=".3f",       # Format values to 2 decimal places
    cmap="copper", # Color palette
    linewidths=0.5,  # Add lines between cells
    cbar_kws={'label': 'B Field (G)'}
)
ax.set_ylabel = 'Wiggle Amp (Vpp)'

