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
from fit_functions import sinc2, parabola, FixedSin, sin
from scipy.optimize import curve_fit
from library import *
from tabulate import tabulate

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import re
import os

data_folder = 'F:\\Analysis Scripts\\Contact-Correlations\\wiggle_cal\\data'

files = [
	# "2026-12-02_E_e.csv", 
         "2024-03-28_G_e.dat"
		 ]

run_dir = "_and_".join([f"{f[:-4]}" for f in files])

fit_func =sinc2

# def func(x, omega, A, phi, C, K, c):
# 	return A*np.sin(omega*x - phi) + C + K*np.exp(-x/c)

try:
	os.mkdir(f"{data_folder}\\{run_dir}")
except:
	pass 

d_list = []
for f in files:
	d = Data(f).data 
	d['run'] = f[:-4]
	d_list.append(d)

data =  pd.concat(d_list, ignore_index=True)


wiggle_freq = 0.05 #kHz
sin_fixed, __, __ = FixedSin(np.zeros((2,2)), wiggle_freq)

if fit_func == sinc2:
	cols = ['A','x0','sigma','C']
else:
	cols = ['A','x0','C']
e_cols = [f"e_{x}" for x in cols]

times = np.unique(data['time1'])
if "amp" in data.columns:
	amps = np.unique(data['amp'])
else:
	amps=[0.5]

amp_fits = {}
fig, axs = plt.subplots(len(amps), len(times), figsize=(35, 4*len(amps)), sharex=True, sharey=True)
fig2, axs2 = plt.subplots(len(amps), 1, figsize=(9, 3*len(amps)), sharex=True)

if len(amps) == 1:
	axs = np.expand_dims(axs, axis=0)
	axs2 = np.expand_dims(axs2, axis=0)

def fit_single_time(d, t, ax):
	# fit df for a single wiggle time
	ax.set_xlabel(f"freq (MHz), {t} ms")

	# fit fraction95 vs. freq with Sinc2
	x, y = d['freq'], d['fraction95']

	if fit_func == sinc2:
		p0=(0.4, 44.82, .02, 0)
	else:
		# parabola, truncated x to cut off wings
		p0 = (-0.5, 44.82, np.max(y))
		y = y[(x < 44.87) & (x > 44.78)]
		x = x[(x < 44.87) & (x > 44.78)]

	popts, pcov = curve_fit(fit_func, x, y, p0=p0)
	perr = np.sqrt(np.diag(pcov))

	ax.plot(x, y, color="plum")
	xfit = np.linspace(min(x), max(x), 100)
	ax.plot(xfit, fit_func(xfit, *popts), ls='-', marker="", color="hotpink",
					label="")

	# convert peak freq to B field
	B = B_from_FreqMHz(popts[1])
	Berr = np.abs(B-B_from_FreqMHz(popts[1]+perr[1]))

	return popts, perr, B, Berr

def fit_B(time_list, B_list, e_B_list, ax, wiggle_freq, amp, fit_freq):
	# fit B vs. time
	if fit_freq:
		param_bounds = [[0, 0, 0, 0],[np.inf, np.inf, 2*np.pi, np.inf]]
		guess = [0.01, wiggle_freq*2*np.pi, 1, 202.14]	
		func = sin
		fit_params=['Amplitude','Freq', 'Phase','Offset']
	else:
		param_bounds = [[0, 0, 0],[np.inf, 2*np.pi, np.inf]]
		guess = [0.01, 1, 202.14]
		func = sin_fixed
		fit_params=['Amplitude','Phase','Offset']

	popt, pcov = curve_fit(func, time_list, B_list, sigma=e_B_list, bounds=param_bounds, p0=guess)
	perr = np.sqrt(np.diag(pcov))

	if fit_freq:
		pkhz = popt.copy()
		perrkhz = perr.copy()

		pkhz[1] /= 2*np.pi
		perrkhz[1] /= 2*np.pi

		parameter_table = tabulate([['Values', *pkhz],	['Errors', *perrkhz]], headers=fit_params)

	else:
		parameter_table = tabulate([['Values', *popt],	['Errors', *perr]], headers=fit_params)

	print("Field calibration:")
	print("")
	print(parameter_table)

	# plot B vs. time
	xx = np.linspace(np.min(time_list), np.max(time_list), 500)
	ax.plot(xx, func(xx, *popt), color="orchid", ls="-", marker="", label=f"{amp} Vpp")
	ax.axhline(popt[-1], color="lightgrey", marker="", ls="--", label=f"B={popt[-1]:.3f}$\pm${perr[-1]:.3f}")
	if fit_freq:
		ax.errorbar(time_list, B_list, yerr=e_B_list, **MW_styles[0],
							label=f"f={pkhz[1]:.3f}$\pm${perrkhz[1]:.3f}\n$\phi$={popt[2]:.2f}$\pm${perr[2]:.2f}\nA={popt[0]:.3f}$\pm${perr[0]:.3f}")
	else:
		ax.errorbar(time_list, B_list, yerr=e_B_list, **MW_styles[0],
							label=f"$\phi$={popt[1]:.2f}$\pm${perr[1]:.2f}\nA={popt[0]:.3f}$\pm${perr[0]:.3f}")
	ax.set_xlabel('time [ms]')
	ax.set_ylabel('field [G]')
	ax.ticklabel_format(style='plain', useOffset=False)
	ax.legend(loc=8, framealpha=0.95)

	return popt, perr

def make_freq_df(amp, time_list, popt_list, perr_list, B_list, e_B_list):
	# # create summary dataframe of analysis and export
	data_dict = {'time':time_list, 'popt':popt_list, 'perr':perr_list, 'B':B_list, 'e_B':e_B_list}	
	data_df = pd.DataFrame.from_dict(data_dict)
	# Extract elements of popt and perr lists into their own columns
	split_df1 = pd.DataFrame(data_df['popt'].tolist(), columns=cols)
	split_df2 = pd.DataFrame(data_df['perr'].tolist(), columns = e_cols)
	data_df = pd.concat([data_df, split_df1], axis=1)
	data_df = pd.concat([data_df, split_df2], axis=1)
	data_df.drop(['popt','perr'],axis=1, inplace=True)

	data_df.to_csv(f"{data_folder}\\{run_dir}\\{amp}Vpp_analysis_summary.csv")

import pandas as pd

def update_Bcal_file(popt, perr, run_dir, wiggle_freq, amp):
    summ_path = r'F:\Analysis Scripts\Contact-Correlations\wiggle_cal\field_cal_summary.csv'
    
    # 1. Structure the new calibration data
    fcal_dict = {
        'run': run_dir, 'wiggle_freq': wiggle_freq, 'wiggle_amp': amp, 
        'B_amp': popt[0], 'B_phase': popt[1], 'B_offset': popt[2],
        'e_B_amp': perr[0], 'e_B_phase': perr[1], 'e_B_offset': perr[2]
    }
    fcal_df = pd.DataFrame([fcal_dict])

    # 2. Read the existing summary file safely
    try:
        summ_df = pd.read_csv(summ_path)
    except FileNotFoundError:
        summ_df = pd.DataFrame(columns=fcal_dict.keys())

    # 3. Drop only the row that matches BOTH the directory AND this specific amplitude
    # This preserves your other amplitudes for the same run directory.
    match_condition = (summ_df['run'] == run_dir) & (summ_df['wiggle_amp'] == amp)
    
    if match_condition.any():
        summ_df = summ_df[~match_condition]

    # 4. Append and save
    update_df = pd.concat([summ_df, fcal_df], ignore_index=True)
    update_df.to_csv(summ_path, index=False)


for i, amp in enumerate(amps):

	popt_list = []
	perr_list = []
	B_list = []
	e_B_list = []
	time_list = []

	if "amp" in data.columns:
		amp_data = data[data['amp'] == amp]
	else:
		amp_data = data

	axs[i, 0].set_ylabel(f"f95, {amp} Vpp")

	for j, t in enumerate(times):
		axs[-1, j].set_xlabel(f"freq (MHz), {t} ms")
		d = amp_data[(amp_data['time1'] == t)]

		if (len(d) == 0) or (len(d) < len(cols)):
			print(f"skipping Vpp={amp} and t={t}")
			continue

		popts, perr, B, Berr = fit_single_time(d, t, axs[i, j])

		popt_list.append(popts)
		perr_list.append(perr)
		B_list.append(B)
		e_B_list.append(Berr)

		time_list.append(t)

	make_freq_df(amp, time_list, popt_list, perr_list, B_list, e_B_list)

	# fit B vs. time
	popt, perr = fit_B(time_list, B_list, e_B_list, axs2[i], wiggle_freq, amp, fit_freq=True)
	
	update_Bcal_file(popt, perr, run_dir, wiggle_freq, amp)

axs2[0].set_title(run_dir + ' ' + str(wiggle_freq) + " kHz")
	
plt.figure(fig)
plt.savefig(f"{data_folder}\\{run_dir}\\freq_fits.png", bbox_inches='tight')

plt.figure(fig2)
plt.savefig(f"{data_folder}\\{run_dir}\\{amp}Vpp_field.png", bbox_inches='tight')