# %% Load data (run once)
import sys
import pandas as pd
import matplotlib.pyplot as plt

analysis_folder = r'\\UNOBTAINIUM\Carmen_Sandiego\Analysis Scripts\analysis'
if analysis_folder not in sys.path:
    sys.path.append(analysis_folder)

from data_class import Data

measurement_type = 'UShot' # or TShot

files = [
    '2026-11-03_A_e.csv', '2026-11-04_B_e.csv', '2026-11-05_A_e.csv',
    '2026-11-06_A_e.csv', '2026-11-09_A_e.csv', '2026-11-10_A_e.csv',
    '2026-11-11_A_e.csv', '2026-11-12_C_e.csv', '2026-11-19_A_e.csv',
    '2026-11-20_A_e.csv', '2026-11-23_A_e.csv', '2026-11-24_A_e.csv',
    '2026-11-25_A_e.csv', '2026-11-27_A_e.csv', '2026-11-30_A_e.csv',
    '2026-12-01_A_e.csv', '2026-12-02_B_e.csv', '2026-12-03_A_e.csv',
]

if measurement_type == 'TShot':
    columns = {'EF': 'EFkHz', 'ToTF': 'Li.ToTF', 'N': 'Li.nfit'}
elif measurement_type == 'UShot':
    columns = {'EF': 'EFkHz', 'ToTF': 'ToTF', 'N': 'N'}

rows = []
for file in files:
    run = Data(file)
    row = {'date': file[:10]}
    for name, column in columns.items():
        row[f'{name}_mean'] = run.data[column].mean()
        row[f'{name}_std'] = run.data[column].std(ddof=0)
    rows.append(row)

summary = pd.DataFrame(rows)
#%% calculate average between two dates
time_window_start = '2026-11-19'
time_window_end = '2026-12-03'

in_window = summary['date'].between(time_window_start, time_window_end) 
window = summary[in_window]

time_window_EFkHz_avg = np.mean(window['EF_mean'])
time_window_ToTF_avg = np.mean(window['ToTF_mean'])
time_window_N_avg = np.mean(window['N_mean'])

# %% Plot (rerun as often as you like)
# (axes position, short name, title, y label)
panels = [
    ((0, 0), 'EF',   'Fermi Energy over time', r'$E_F$ (kHz)'),
    ((0, 1), 'ToTF', r'$T/T_F$ over time',     r'$T/T_F$'),
    ((1, 0), 'N',    'Number over time',       'Number'),
]

fig, ax = plt.subplots(2, 2, figsize=(12, 10))
ax[1, 1].remove()

for position, name, title, ylabel in panels:
    a = ax[position]
    a.errorbar(summary.loc[~in_window, 'date'], summary.loc[~in_window, f'{name}_mean'],
                   yerr=summary.loc[~in_window, f'{name}_std'], fmt='o', capsize=4, color='blue')
    a.errorbar(summary.loc[in_window, 'date'], summary.loc[in_window, f'{name}_mean'],
               yerr=summary.loc[in_window, f'{name}_std'], fmt='o', capsize=4, color='red')

    window_avg = window[f'{name}_mean'].mean()
    a.axhline(window_avg, color='gray', linestyle='--',
              label=f'Avg {time_window_start} to {time_window_end}: {window_avg:.3g}')
    
    a.set(title=title, xlabel='Date', ylabel=ylabel)
    plt.setp(a.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')
    a.legend()

fig.tight_layout()
plt.show()
# %%
