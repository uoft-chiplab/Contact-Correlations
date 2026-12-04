import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
import sys 
from scipy.optimize import curve_fit

analysis_folder = 'f:\\Analysis Scripts\\analysis'
if analysis_folder not in sys.path:
	sys.path.append(analysis_folder)

from fit_functions import FixedSinkHz, sinc2

def generate_spectra_scanlist(trf, f0, n_peak, n_bg, max_bg_freq_in_width=2):
	"""Generates a scanlist for a sinc^2 spectra s.t. the peak is well sampled
	   and only a few points are sampled beyond the Fourier width.
	   trf - time of the pulse in us
	   f0 - frequency centre of the spectra in MHz
	   n_peak - number of points to sample in peak
	   n_bg - number of points to sample outside Fourier width
	   max_bg_freq_in_width - max freq in bg list as multiple of width
	"""
	freq_width = 1/trf

	# sample around peak with arcsin, s.t. you weigh more near the peak.
	peak_shift_freqs = np.arcsin(np.linspace(0, 1, n_peak // 2 + 1, endpoint=False))/(np.pi/2) * freq_width

	# add the flipped shifts, ignoring the centre
	peak_shift_freqs = np.concat([-peak_shift_freqs[1:], peak_shift_freqs])

	# actual freqs obtained by adding to centre freq
	peak_freqs =  peak_shift_freqs + f0
	# sample uniformly in the bg, alternating sides
	max_bg = max_bg_freq_in_width * freq_width
	distance_from_centre = np.linspace(max_bg, freq_width, n_bg)
	distance_from_centre[::2] = -1 * distance_from_centre[::2]

	return np.sort(peak_freqs)#np.sort(np.concat([peak_freqs, bg_freqs]))

def B_to_f0(x):
    """
    For a given field, return the a->b transition frequency in MHz
    """
    xs = [44.8011, 44.8167, 44.8324, 44.848, 44.8636, 44.8792] #a-b
    ys = [202., 202.1, 202.2, 202.3, 202.4, 202.5]
    
    return np.interp(x,ys,xs)

SHOW_SCANLIST = True
export = False
shuffle = True

pulsetime = 0.04 # ms
wait = 0.01 # ms
vva = 2.0
n_repeat = 1

start, stop, N = 44.75, 44.89, 15 # start freq, stop freq, N points per scan

###expected phase shift based on frequency of mod (and temp etc in theory)
# shift = 0.7/2/np.pi * 1/fs*1000 

# to go in csv
amp_drive = np.array([2]) # Vpp
fs = np.array([.05]) # kHz
t = np.linspace(0.1,30.1, 8) # ms
# t = np.append(t, np.linspace(t[-1]*2, t[-1]*2+1/.5, 3))
t = np.append(t,[])

###expected time accounting for 1/2 pulse length since the dimer is formed in the middle of the pulsetime
t_pulse = np.round(t - pulsetime/2, 2) # round to ADWin resolution of 10 us

predict_peak = False # cluster points around predicted transfer peak 

# add any parameters to be repeated here
params = {"ts": t_pulse, 
          "amps": amp_drive}

module_folder = 'E:\\Analysis Scripts\\analysis'
if module_folder not in sys.path:
	sys.path.insert(0, 'E:\\Analysis Scripts\\analysis')

for f in fs:
    fname = f"phase_shift_scanlist_97_FieldCal_{f}kHz.csv"

    if SHOW_SCANLIST:
        ##getting the field wiggle calibration done previously 
        field_cal_path = r"field_cal_summary.csv"
        field_cal_df = pd.read_csv(field_cal_path)
        field_params = field_cal_df[['B_amp', 'B_phase', 'B_offset']].values[0]

        try:
            field_cal_df = field_cal_df[(field_cal_df['wiggle_freq'] == f)].tail(1) #& (field_cal_df['wiggle_amp'] == amp)

            ##plotting field calibration 
            t2 = np.linspace(min(t), max(t), 100)
            field_params = field_cal_df[['B_amp', 'B_phase', 'B_offset']].values[0]

            p0 = [0.07,6,202.1]
            y = np.sin((f*2*np.pi)*t-field_cal_df['B_phase'].values)
            sin, __, __ = FixedSinkHz(y, f)

            popts, pcov = curve_fit(sin, t, y, p0, bounds=([0, 0, 0], [np.inf, 2*np.pi, np.inf]))
            perrs = np.sqrt(np.diag(pcov))

            plt.plot(t, np.sin((f*2*np.pi)*t-field_cal_df['B_phase'].values), marker="o", ls="", color="hotpink", label = 'Chosen Time')
            plt.plot(t2, np.sin((f*2*np.pi)*t2-field_cal_df['B_phase'].values), marker="", ls="-", color="hotpink")

            plt.xlabel("time (ms)")
            plt.ylabel("B (au)")
            plt.legend()

        except:
            print("no previous calibration reference for comparison, setting phase to 0")

            sin, __, __ = FixedSinkHz(np.sin((f*2*np.pi)*t), f)
            plt.plot(t, np.sin((f*2*np.pi)*t), marker="o", ls="", color="hotpink", label = 'Chosen Time')
            plt.plot(t2, np.sin((f*2*np.pi)*t2), marker="", ls="-", color="hotpink")

            plt.xlabel("time (ms)")
            plt.ylabel("B (au)")
            plt.legend()

            

    else:
        sin, __, __ = FixedSinkHz(np.sin((f*2*np.pi)*t), f)

    ####exporting scan list to excel
    pmesh = np.meshgrid(*params.values())

    Ps = {k:pmesh[i].flatten() for i, k in enumerate(params.keys())}
    Ps["chargetimes"] = 35 - Ps["ts"] - pulsetime - wait
    
    if predict_peak:
        #generate a list of f0s based on B for each time we choose 
        #using t because I want the f0 associated with the time that the phase shift is measured at
        Bs = sin(t, *field_params)
        predicted_f0s = B_to_f0(Bs)
        # option to plot predicted f0s

        #generate scanlist for each f0
        f0slist = []   
        for f0s in predicted_f0s:
            f0slist.append(np.linspace(start, stop, N)) #(generate_spectra_scanlist(pulsetime*1000, f0s, 14, 3, max_bg_freq_in_width=2))
    else:
        f0slist=[np.linspace(start, stop, N)]*len(Ps["chargetimes"])
    
    if shuffle:
        np.random.default_rng().shuffle(f0slist)

    Ps["freq"] = f0slist

    scan_df = pd.DataFrame(Ps)
    scan_df = scan_df.explode('freq')

    if n_repeat > 1:
         scan_df = scan_df.loc[scan_df.index.repeat(n_repeat)].reset_index(drop=True)
    
    scan_df.to_csv(fname, index=False)
