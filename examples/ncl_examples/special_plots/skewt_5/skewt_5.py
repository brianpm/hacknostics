# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # skewt_5: a panel of skew-T plots
#
# Python version of NCL's [`skewt_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_5.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Paneling skew-T plots (`skewtOpts@Panel = True` with `gsn_panel`)
# - An uneven panel layout: 2, 1 and 2 plots per row (`gsnPanelRowSpec`)
# - Turning off the wind column (`DrawWind = False`), which NCL's panel version cannot draw
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# `sounding.testdata` is the 30-level tropical sounding of skewt_2; as there, NCL adds 2 °C to the temperature "for demo purposes".
# NCL's script draws the same sounding five times to show the layout. Tiers: MetPy → numpy.

# %%
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import metpy.calc as mpcalc
import numpy as np
import pandas as pd
from metpy.plots import SkewT
from metpy.units import units

from hackn.data import fetch
from hackn.skewt import ncl_skewt, plot_data

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
# %%
d = np.loadtxt(fetch("sounding.testdata"))
p, z, tc, tdc = d[:, 1], d[:, 2], d[:, 5] + 2.0, d[:, 9]
ok = p >= 100
P, T, Td = p[ok] * units.hPa, tc[ok] * units.degC, tdc[ok] * units.degC

# %% [markdown]
# ## Tiers: which parcel?
# Each NCL panel lifts a parcel from the lowest level. That parcel is very sensitive to the lowest few metres; forecasters also use a
# **mixed-layer parcel**, with the mean potential temperature and mean mixing ratio of the lowest 100 hPa, and the **most unstable parcel**
# in the lowest 300 hPa. The mixed-layer parcel is computed with MetPy and with numpy (pressure-weighted means, by the trapezoid rule).

# %%
ml_p, ml_t, ml_td = mpcalc.mixed_parcel(P, T, Td, depth=100 * units.hPa)                       # MetPy

kappa = 2 / 7                                                                                   # numpy
pl = np.append(p[ok][p[ok] > p[0] - 100], p[0] - 100)                                           # levels in the layer, closed at 100 hPa up
tl = np.interp(-pl, -p[ok], tc[ok]) + 273.15
tdl = np.interp(-pl, -p[ok], tdc[ok])
th = tl * (1000 / pl) ** kappa
e = 6.112 * np.exp(17.67 * tdl / (tdl + 243.5))
w = 0.622 * e / (pl - e)
th_mean = np.trapezoid(th, pl) / (pl[-1] - pl[0])
w_mean = np.trapezoid(w, pl) / (pl[-1] - pl[0])
t_ml_np = th_mean * (p[0] / 1000) ** kappa - 273.15
e_ml = w_mean * p[0] / (0.622 + w_mean)
td_ml_np = 243.5 * np.log(e_ml / 6.112) / (17.67 - np.log(e_ml / 6.112))
np.testing.assert_allclose([ml_t.to("degC").m, ml_td.to("degC").m], [t_ml_np, td_ml_np], atol=0.3)

parcels = {}
for name, (pp, tt, dd) in {"surface": (P[0], T[0], Td[0]),
                           "mixed layer (100 hPa)": (ml_p, ml_t, ml_td),
                           "most unstable (300 hPa)": mpcalc.most_unstable_parcel(P, T, Td, depth=300 * units.hPa)[:3]}.items():
    sel = P <= pp
    Pp = np.concatenate([[pp.m], P[sel].m]) * units.hPa
    Tp = np.concatenate([[tt.to("degC").m], T[sel].m]) * units.degC
    Dp = np.concatenate([[dd.to("degC").m], Td[sel].m]) * units.degC
    prof = mpcalc.parcel_profile(Pp, tt, dd)
    cape, cin = mpcalc.cape_cin(Pp, Tp, Dp, prof)
    parcels[name] = dict(p0=pp.m, t0=tt.to("degC").m, td0=dd.to("degC").m, P=Pp, T=Tp, prof=prof, cape=cape.m, cin=cin.m)
print(pd.DataFrame(parcels).T[["p0", "t0", "td0", "cape", "cin"]].astype(float).round(1))

# %% [markdown]
# The surface parcel and the most unstable parcel are the same here (the lowest level is the most unstable), with about 3200 J/kg. Mixing
# the lowest 100 hPa cuts that to about 500 J/kg and adds some CIN: the dew point falls quickly above the surface, so the mixed parcel is
# 3 °C drier and saturates higher up.

# %% [markdown]
# ## Plot 1: NCL look
# Five copies in rows of 2, 1 and 2, no wind column. NCL's panel version prints the thermodynamic line inside each frame; here it sits
# above each frame as in the single plots.

# %%
fig = plt.figure(figsize=(7, 11.5))
gs = fig.add_gridspec(3, 4, hspace=0.32, wspace=0.5, left=0.07, right=0.97, top=0.92, bottom=0.04)
slots = [gs[0, 0:2], gs[0, 2:4], gs[1, 1:3], gs[2, 0:2], gs[2, 2:4]]
from hackn.skewt import background
for k, slot in enumerate(slots):
    ax = fig.add_subplot(slot)
    background(ax, f"Raob Data: {k + 1}", color_fill=True, draw_wind=False, label_size=5.5, title_size=9, title_x=0.25)
    plot_data(ax, p, tc, tdc, z, lw=1.5, info_size=4.5, z_size=4.5)
fig.suptitle("Panel: No Wind Barbs", fontsize=15)
fig.savefig(FIG / "skewt_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A panel that compares something.** Five copies of one plot show the layout but nothing else. The same sounding with the three common
#   parcel choices side by side shows how much the CAPE depends on that choice, which a single number under a title hides.
# - **Shared axes**: one pressure axis on the left and one temperature label, so the panels can be compared level by level.
# - CAPE (red) and CIN (blue, below the equilibrium level only) shaded, with each parcel's starting point marked.

# %%
fig = plt.figure(figsize=(13, 5.6))
axes = []
for k, (name, r) in enumerate(parcels.items()):
    skew = SkewT(fig, rotation=45, subplot=(1, 3, k + 1), aspect=80)
    skew.ax.set_ylim(1050, 100)
    skew.ax.set_xlim(-40, 45)
    skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.25, linewidths=0.6)
    skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.25, linewidths=0.6)
    skew.shade_cape(r["P"], r["T"], r["prof"], alpha=0.3)
    el_p, _ = mpcalc.el(r["P"], r["T"], r["prof"].to("degC"), r["prof"])
    below = r["P"] >= el_p                            # CIN only below the equilibrium level, where it counts
    skew.shade_cin(r["P"][below], r["T"][below], r["prof"][below], alpha=0.3)
    skew.plot(P, T, color="#c0392b", lw=1.8)
    skew.plot(P, Td, color="#1f6fb2", lw=1.8)
    skew.plot(r["P"], r["prof"].to("degC"), color="k", lw=1.2, ls="--")
    skew.ax.plot(r["t0"], r["p0"], "o", color="k", ms=6, zorder=5)
    skew.ax.set_title(f"{name}\nCAPE {r['cape']:.0f} J/kg, CIN {r['cin']:.0f} J/kg", fontsize=10.5, loc="left")
    skew.ax.set_xlabel("Temperature (°C)" if k == 1 else "")
    if k:
        skew.ax.set_ylabel("")
        skew.ax.tick_params(labelleft=False)
    else:
        skew.ax.set_ylabel("Pressure (hPa)")
    axes.append(skew.ax)
fig.suptitle("One sounding, three parcels (red: temperature +2 °C as in NCL; blue: dew point; dashed: parcel)", x=0.06, ha="left",
             fontweight="bold", fontsize=12)
fig.subplots_adjust(left=0.06, right=0.99, top=0.83, bottom=0.1, wspace=0.06)
fig.savefig(FIG / "skewt_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_panel(wks, plot, (/2,1,2/), resP)` with `gsnPanelRowSpec = True` → a `GridSpec` with 4 columns, each plot spanning 2; the middle
#   row's plot spans columns 1–2, which centres it.
# - NCL cannot panel the wind barbs (they are drawn by `wmbarb`, not a plot object), hence `DrawWind = False`. Matplotlib has no such limit:
#   `plot_data(..., wspd, wdir)` works in any axes.
# - `SkewT(fig, subplot=(1, 3, k))` puts MetPy skew-Ts in a grid; `mpcalc.mixed_parcel` and `most_unstable_parcel` give the parcels.
