"""
plot heating rate vs B wiggle amplitude
"""

# preamble
from base_code import dependencies # adds analysis paths to sys.path
from base_code.settings import load_dfs, style, style_fit
from base_code.heating import linear, quadratic, sat_fit, linear_no_offset, avg_df, heating_fit

# from constants import *
from scipy.optimize import curve_fit
import uncertainties.unumpy as unp

import numpy as np
import matplotlib.pyplot as plt 

# paths 

# this selects all files that are not excluded e.g. have exclude = 0
files =  [#'2026-12-03_N_e.csv',
        # '2026-12-10_N_e.csv',
        '2026-12-22_D_e.csv'
        ]

fnames = [f[:-6] for f in files] # remove file extension
figname = "_".join(fnames)

############## LOAD DATA ##############
xparam = 'time (ms)'
t_fit_max = 180  # ms; points at or after this are plotted but not fit
group_by = ['Vpp', 'freq']

more_plotting = ['asqzeta','C','heating']

dfs = load_dfs(files)
dfs = dfs[~((dfs['Vpp']==1.6)&(dfs['time (ms)']==30.0))]

avg = avg_df(dfs, group_by, xparam)

yname = 'heating_subtracted'

############## FITTING ##############
fits, unique_Vpps = heating_fit(dfs, avg, group_by, xparam, t_fit_max, subtract_bg_heating=False)	

### summary: asqzeta, C, heating vs omega/EF
fig, ax_zetaC = plt.subplots(3, 1, figsize=(10,10), sharex=True)
axs_zetaC_flat = ax_zetaC.flatten()


mod = fits[(fits['freq'] > 0)]

fitmod = fits[(fits['freq'] > 0) & (fits['Vpp'] < 0.5)]
xxfit = fitmod['Bamp']**2
yyfit, yyfit_n = unp.nominal_values(fitmod['heating'].values), unp.std_devs(fitmod['heating'].values)

xx_all = mod['Bamp']**2 # mG
exx = mod['e_Bamp']**2

yy = mod['heating'].values
yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

# fit to line
popts, perr = curve_fit(linear_no_offset, xxfit, yyfit)
poptsq, perrq = curve_fit(quadratic, xx_all, yy_n, p0=[1e4])
poptsat, perrsat = curve_fit(sat_fit, xx_all, yy_n, p0=[1, 1])

axs_zetaC_flat[1].axhline(0, ls=":", color="gray", marker="")

xx_plot = np.linspace(np.min(xx_all), np.max(xx_all), 100)

# axs_zetaC_flat[0].plot(xx_plot, quadratic(xx_plot, *poptsq), ls="--", marker="", label="quadratic", **style_fit(1))
axs_zetaC_flat[0].plot(xxfit, linear_no_offset(xxfit, *popts), ls="-", marker="", label="linear", **style_fit(0))
axs_zetaC_flat[0].plot(xx_plot, sat_fit(xx_plot, *poptsat), ls="-.", marker="", label=r"$a(1-\exp^{(-x/x_o)})$", **style_fit(2))

for (_, r), x, ex, y, ey in zip(mod.iterrows(), xx_all, exx, yy_n, yy_s):
    if y > 0:
        if r['freq'] == 0:
            st = style(0, 0, bg=True)
        else:
            st = style(unique_Vpps.index(r['Vpp']), 0, bg=False)
        axs_zetaC_flat[0].errorbar(x, y, yerr=ey, xerr = ex, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'])
        
axs_zetaC_flat[1].errorbar(xx_all, yy_n - linear_no_offset(xx_all, *popts), yerr=yy_s, xerr = exx, marker='o', linestyle='',
            **style_fit(0))

# axs_zetaC_flat[1].errorbar(xx_all, yy_n - quadratic(xx_all, *poptsq), yerr=yy_s, xerr = exx, marker='o', linestyle='',
            # **style_fit(1))

yy = mod['heating_norm'].values

yy_n, yy_s = unp.nominal_values(yy), unp.std_devs(yy)

for i, ((_, r), x, ex, y, ey) in enumerate(zip(mod.iterrows(), xx_all, exx, yy_n, yy_s)):
    # if i == 0:      # skip the first data point
    #     continue
    if y > 0:
        if r['freq'] == 0:
            st = style(0, 0, bg=True)
        else:
            st = style(unique_Vpps.index(r['Vpp']), 0, bg=False)
        axs_zetaC_flat[2].errorbar(x, y, yerr=ey, xerr=ex, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'])

axs_zetaC_flat[0].legend()
if yname == 'heating_subtracted':
     axs_zetaC_flat[0].set_ylabel(r'Excess Heating $\dot{E}$ [kHz/ms]')
else:
    axs_zetaC_flat[0].set_ylabel(r'Heating $\dot{E}$ [kHz/ms]')
axs_zetaC_flat[1].set_ylabel(r'$\dot{E}$ Residuals [kHz/ms]')
# axs_zetaC_flat[2].set_ylabel(r'$a^2\zeta$')
axs_zetaC_flat[2].set_ylabel(r'$\dot{E}/(Bamp/0.05)^2$ [EkHz/ms]')

axs_zetaC_flat[2].set(xlabel=r'$A^2$ (G)$^2$')
# axs_zetaC_flat[0].set(xlabel=r'$A^2$ (G)$^2$')

fig.tight_layout()

fig, ax = plt.subplots()

fitmod = fits[(fits['Bamp'] > 0.01) & (fits['Bamp'] < 0.08)]

xs2 = fitmod['freq']
yy2 = fitmod['heating_norm'].values

yy_n2, yy_s2 = unp.nominal_values(yy2), unp.std_devs(yy2)
for i, ((_, r), x, y, ey) in enumerate(zip(fitmod.iterrows(), xs2, yy_n2, yy_s2)):
    # if i == 0:      # skip the first data point
    #     continue
    if y > 0:
        if r['freq'] == 0:
            st = style(0, 0, bg=True)
        else:
            st = style(unique_Vpps.index(r['Vpp']), 0, bg=False)
        ax.errorbar(x, y, yerr=ey, marker=st['marker'], linestyle='',
                    color=st['color'], markerfacecolor=st['mfc'],
                    markeredgecolor=st['mec'], label=f'{r['Bamp']:0.3f} G')
# ax.plot(x, yy_n, label=f'{mod['Vpp']}', color=color[i])
ax.set( ylabel = r'$\dot{E}/(Bamp/0.05)^2$ [EkHz/ms]',
xlabel = r'$\omega$'
)
ax.legend()

plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/linear_resp_{figname}_fits.pdf")
# fit heating rates to line vs B

zero = fits.loc[fits['freq'] == 0, 'heating']
if not zero.empty:
    y, ey = zero.iloc[0].n, zero.iloc[0].s
    ax_heating = axs_zetaC_flat[more_plotting.index('heating')]
    ax_heating.axhline(y, linestyle='--',
        color="lightgrey", label='background', marker="")
    ax_heating.axhspan(y-ey, y+ey, alpha=0.5, color="lightgrey")
    ax_heating.legend()


plt.savefig(f"F:/Analysis Scripts/Contact-Correlations/plots/linear_resp_{figname}.pdf")