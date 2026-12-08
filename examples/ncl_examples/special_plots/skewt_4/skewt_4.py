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
# # skewt_4: two soundings on one skew-T
#
# Python version of NCL's [`skewt_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_4.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Drawing one skew-T background and two soundings on it
# - Colours and dash patterns for each sounding (`colTemperature`, `colDewPt`, `linePatternDewPt`, `colWindP`)
# - Moving the wind-barb column of the second sounding (`xpWind`) and thinning it (`Wthin`)
# - Turning off the height labels and the thermodynamic text (`PrintZ`, `ThermoInfo`)
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# `sounding_ATS.dat` is a rawinsonde ascent of 65 levels from 846 to 213 hPa (the station is about 1.7 km up). The seven columns are
# pressure, temperature, dew point, a fourth column, height, wind speed and direction. NCL's skewt_4 calls the fourth column `q`, but it is
# **relative humidity** (%): it is 30 where T − Td is 18 °C and near 100 where they meet. The file does not give the wind units (NCL's
# comment says "knots or m/s"); barbs are drawn as if the numbers were knots.
#
# **The second sounding is synthetic**: NCL adds 5 °C to the temperature and subtracts `random_normal(5, 1)` from the dew point. A seeded
# numpy generator stands in for NCL's, so the second dew-point curve wiggles differently from NCL's figure. Tiers: MetPy → numpy.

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
d = np.loadtxt(fetch("sounding_ATS.dat"))
p, tc, tdc, rh, z, wspd, wdir = d.T
rng = np.random.default_rng(4)
tc2 = tc + 5
tdc2 = np.minimum(tdc - rng.normal(5, 1, len(p)), tc2)   # NCL does not cap it, but here Td stays below T anyway
print(f"second sounding: dew point lowered by {np.mean(tdc - tdc2):.1f} °C on average")

# %% [markdown]
# ## Tiers: what the change does to the parcel
# Five degrees warmer and five degrees drier at every level: how do the LCL and the CAPE of a parcel from the lowest level change?
# The LCL comes from MetPy and from Bolton's (1980) formula in numpy; CAPE from MetPy.

# %%
def lcl_np(pres, t, td):
    tk, tdk = t + 273.15, td + 273.15
    tl = 1 / (1 / (tdk - 56) + np.log(tk / tdk) / 800) + 56
    return pres * (tl / tk) ** (1004.0 / 287.04), tl - 273.15


rows = {}
for name, t, td in [("observed", tc, tdc), ("+5 °C, drier", tc2, tdc2)]:
    P, T, Td = p * units.hPa, t * units.degC, td * units.degC
    pl, tl = mpcalc.lcl(P[0], T[0], Td[0])
    prof = mpcalc.parcel_profile(P, T[0], Td[0])
    cape, cin = mpcalc.cape_cin(P, T, Td, prof)
    pl_np, tl_np = lcl_np(p[0], t[0], td[0])
    np.testing.assert_allclose([pl.m, tl.to("degC").m], [pl_np, tl_np], atol=1.0)
    rows[name] = {"LCL (hPa)": pl.m, "LCL (°C)": tl.to("degC").m, "LCL numpy (hPa)": pl_np, "CAPE (J/kg)": cape.m, "CIN (J/kg)": cin.m}
print(pd.DataFrame(rows).round(1))

# %% [markdown]
# ## Plot 1: NCL look
# The observed sounding in black (dew point dashed, barbs at every second level), the synthetic one in magenta (barbs every third level, in a
# column moved left from the 45 °C mark to 40 °C at 1013 hPa).

# %%
fig, ax = ncl_skewt("ATS Rawindsonde: Multiple Soundings", color_fill=True)
plot_data(ax, p, tc, tdc, z, wspd, wdir, print_z=False, thermo=False, col_temperature="black", col_dewpt="black", ls_dewpt="--")
plot_data(ax, p, tc2, tdc2, z, wspd, wdir, print_z=False, thermo=False, col_temperature="magenta", col_dewpt="magenta",
          ls_dewpt="--", wthin=3, xp_wind=40.0)
fig.savefig(FIG / "skewt_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A legend and two distinct colours**, each sounding with its temperature solid and its dew point dashed, so the four curves can be
#   told apart without reading the script.
# - **One column of barbs.** Both soundings carry the same winds, so NCL's second column repeats the first at different levels. When
#   soundings do differ in wind, two columns side by side in matching colours work.
# - **The change is marked on the chart**: the LCL of each surface parcel. The drier copy's LCL is about 80 hPa higher. Neither parcel
#   has any CAPE, so no parcel curves are drawn.

# %%
fig = plt.figure(figsize=(7.8, 7.5))
skew = SkewT(fig, rotation=45)
skew.ax.set_ylim(870, 200)
skew.ax.set_xlim(-30, 45)
skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.25, linewidths=0.7)
skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.25, linewidths=0.7)
skew.plot_mixing_lines(colors="#2b6cb0", alpha=0.3, linewidths=0.7)
for (name, t, td), col in zip([("observed", tc, tdc), ("+5 °C, drier", tc2, tdc2)], ["#222222", "#c2187a"]):
    r = rows[name]
    skew.plot(p, t, color=col, lw=2.2, label=f"{name}: T")
    skew.plot(p, td, color=col, lw=1.8, ls="--", label=f"{name}: Td")
    skew.ax.plot(r["LCL (°C)"], r["LCL (hPa)"], "o", color=col, ms=7, zorder=5)
    skew.ax.annotate(f"LCL {r['LCL (hPa)']:.0f} hPa", (r["LCL (°C)"], r["LCL (hPa)"]), xytext=(-10, 0), textcoords="offset points",
                     ha="right", va="center", fontsize=9, color=col,
                     bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
u, v = mpcalc.wind_components(wspd * units.knots, wdir * units.deg)
keep = np.unique([np.abs(p - t).argmin() for t in np.arange(850, 200, -50)])
skew.plot_barbs(p[keep] * units.hPa, u[keep], v[keep], xloc=1.05, length=5.5)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
skew.ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
skew.ax.set_title("Observed sounding and a warmer, drier copy", loc="left", fontweight="bold")
fig.savefig(FIG / "skewt_4_better.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL draws the background once (`draw(skewt_bkgd)`), then each `skewT_PlotData` result, then calls `frame`. In matplotlib, call
#   `plot_data` (or `skew.plot`) twice on the same axes.
# - `dataOpts@colTemperature`, `colDewPt`, `linePatternDewPt = 1` → `col_temperature`, `col_dewpt`, `ls_dewpt="--"`; `xpWind = 40` →
#   `xp_wind=40.0` (NCL places the column at the x of that temperature, in °C, at 1013 hPa).
# - `random_normal(5, 1, nlvl)` → `np.random.default_rng(seed).normal(5, 1, nlvl)`.
