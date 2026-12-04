"""
Plot a trap-averaged contact correlator vs omega/EF for varying T/TF
"""


import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import sys 
import os
# automatically read parent dir, assuming pwd is the directory containing this file

# contact correlation proj folder -- Fast-Modulation-Contact-Correlation-Project
root_project = os.path.dirname(os.getcwd())
# analysis folder
root_analysis = os.path.dirname(root_project)
# network machine

root = os.path.dirname(root_analysis)
module_folder = os.path.join(root_analysis, "analysis")
if module_folder not in sys.path:
	sys.path.append(module_folder)

from UFG_analysis import BulkViscTrap
from library import MW_colors, MW_styles

### Harmonic Trap
ToTFs = np.linspace(0.3, 0.42, 2)
ToTFnom = 0.5
EFnom = 16e3 # nominal, but doesn't really matter since plots are normalized
ToTFs = np.append(ToTFs, ToTFnom)
ToTFs = np.sort(ToTFs)

trap_freqs = np.array([111, 436, 569]) # Hz
barnu = np.prod(trap_freqs)**(1/3)

# set plotting parameters
plt.rcParams['font.size'] = 14
legend_font_size = 10 # makes legend smaller, so plot is visible
fig, axs = plt.subplots(3,1, figsize=(8, 8))

# make frequency array
nus = np.logspace(-3, 1, 120)*EFnom
measuredfreqs = np.array([0.1, 5, 10, 60])*1e3 # in Hz
nus = np.append(nus, measuredfreqs)

# set axes attributes
ax_zeta = axs[0]
ax_zeta.set(xlabel=r'Frequency $\omega/E_F$', ylabel=r'Contact Correlation $\zeta$', yscale='log', xscale='log')

ax_zeta_omega = axs[1]
ax_zeta_omega.set(xlabel=r'Frequency $\omega$ (kHz)', ylabel=r'Contact Correlation $\zeta$', yscale='log', xscale='log')

ax_Edot = axs[2]
ax_Edot.set(xlabel=r'Frequency $\omega/E_F$', ylabel= r'Heating Rate $\dot{E}/E$ (Hz)', yscale='log', xscale='log')

# loop over ToTF
for i, T in enumerate(ToTFs):
    color = MW_colors[i]
    # scale by nominal EF to find EF at new T
    EF = EFnom*T/ToTFnom

    BVT = BulkViscTrap(T, EF, barnu, nus, a0=-2.70e-6)
    label = "$T/T_F=${:.2f}".format(ToTFs[i])

    # split into linear points and measurement specific points
    Edot = BVT.EdotDrude/BVT.Etotal
    zetaDrude = BVT.zetaDrude
    nuoEF = nus/EF
    Nfreqs = len(measuredfreqs)
    if T == ToTFnom:
        ls = "-"
        label += f", $E_F$={EFnom/1e3:.0f} kHz"
    else:
        ls = "--"

    ax_Edot.plot(nuoEF[:-Nfreqs], Edot[:-Nfreqs], ls, label=label, color=color)
    ax_zeta.plot(nuoEF[:-Nfreqs], zetaDrude[:-Nfreqs], ls, label=label, color=color)

    # separate EFs by linestyle
    ax_zeta_omega.plot(nus[:-Nfreqs]/1e3, zetaDrude[:-Nfreqs], ls, label=label, color=color)

    ax_zeta.plot(measuredfreqs/EF, zetaDrude[-Nfreqs:], **MW_styles[i])
    ax_Edot.plot(measuredfreqs/EF, Edot[-Nfreqs:], **MW_styles[i])
    ax_zeta_omega.plot(measuredfreqs/1e3, zetaDrude[-Nfreqs:], **MW_styles[i])

# ax_Edot.legend(prop={'size':legend_font_size})
ax_zeta.legend(prop={'size':legend_font_size}, title="Drude")
# ax_zeta_omega.legend(prop={'size':legend_font_size}")

plt.tight_layout()
plt.show()
