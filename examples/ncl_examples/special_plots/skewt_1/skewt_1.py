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
# # skewt_1: three skew-T backgrounds
#
# Python version of NCL's [`skewt_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_1.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Drawing the background of a skew-T, log p diagram (`skewT_BackGround`)
# - Colour-filled bands between alternate isotherms (`DrawColAreaFill`) and a height scale on the right (`DrawHeightScale`)
# - Temperature in °C instead of °F (`DrawFahrenheit = False`), heights in km instead of thousands of feet (`DrawHeightScaleFt = False`)
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# There are no data: the three plots are empty charts. The tiers compute the chart's curves (dry adiabats, moist adiabats, saturation
# mixing-ratio lines) with NCL's formulas, with MetPy, and with plain numpy. Tiers: MetPy → numpy.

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
from hackn.skewt import ncl_skewt, satlft, tda, tmr

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Tiers: the curves of the chart, three ways
# A skew-T has three families of curves besides isotherms and isobars:
# - **dry adiabats**, lines of constant potential temperature θ: `T = θ (p/1000)^κ`;
# - **moist (pseudo-)adiabats**, the path of a saturated parcel that rains out its condensate; there is no closed form, so they are integrated;
# - **saturation mixing-ratio lines**, the temperature at which saturated air at pressure p holds w g/kg of vapour.
#
# NCL's chart uses old Fortran routines for these (`tda`, `satlft`, `tmr` in `hackn.skewt`; κ = 0.288, a polynomial fit for `tmr`). How far are
# they from MetPy and from a numpy integration? The checks are at 500 hPa for θ = 30 °C and for the moist adiabat through 20 °C at 1000 hPa,
# and at 700 hPa for the 8 g/kg line.

# %%
P = 500.0
# dry adiabat: NCL (kappa = 0.288), MetPy (kappa = Rd/cp = 0.2857), numpy
t_dry_ncl = tda(30.0, P)
t_dry_mp = mpcalc.dry_lapse(P * units.hPa, 30 * units.degC, 1000 * units.hPa).to("degC").m
t_dry_np = (30 + 273.15) * (P / 1000) ** (2 / 7) - 273.15        # kappa = Rd/cp = 2/7 for an ideal diatomic gas, as in MetPy

# moist adiabat: NCL's satlft is done here with MetPy; numpy integrates dT/dp with 4th-order Runge-Kutta
def dTdp(p, t):                                       # pseudo-adiabatic lapse rate in pressure (K/hPa), t in K
    es = 6.112 * np.exp(17.67 * (t - 273.15) / (t - 29.65))
    rs = 0.622 * es / (p - es)
    lv, rd, cp = 2.501e6, 287.04, 1004.67
    return (rd * t + lv * rs) / (p * (cp + lv**2 * rs * 0.622 / (rd * t**2)))

t, dp = 293.15, -1.0
for p in np.arange(1000.0, P, dp):
    k1 = dTdp(p, t); k2 = dTdp(p + dp / 2, t + dp / 2 * k1); k3 = dTdp(p + dp / 2, t + dp / 2 * k2); k4 = dTdp(p + dp, t + dp * k3)
    t += dp / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
t_moist_np = t - 273.15
t_moist_mp = satlft(20.0, P)[0]

# 8 g/kg line at 700 hPa: NCL's polynomial, MetPy, numpy (invert the Magnus formula)
t_mix_ncl = tmr(8.0, 700.0)
t_mix_mp = mpcalc.dewpoint(mpcalc.vapor_pressure(700 * units.hPa, 8 * units("g/kg"))).m
e = 700 * 0.008 / (0.622 + 0.008)
t_mix_np = 243.5 * np.log(e / 6.112) / (17.67 - np.log(e / 6.112))

np.testing.assert_allclose(t_dry_mp, t_dry_np, atol=0.05)
np.testing.assert_allclose(t_moist_mp, t_moist_np, atol=0.3)
np.testing.assert_allclose(t_mix_mp, t_mix_np, atol=0.1)
print(pd.DataFrame({"NCL": [t_dry_ncl, np.nan, t_mix_ncl], "MetPy": [t_dry_mp, t_moist_mp, t_mix_mp],
                    "numpy": [t_dry_np, t_moist_np, t_mix_np]},
                   index=["dry adiabat 30 °C @ 500", "moist adiabat 20 °C @ 500", "8 g/kg @ 700"]).round(2))

# %% [markdown]
# The dry adiabat differs by about 0.4 °C at 500 hPa because NCL's κ is 0.288 rather than R/cp = 2/7 = 0.2857; on the chart that is under a
# line width. The mixing-ratio lines agree to a few hundredths of a degree.

# %% [markdown]
# ## Plot 1: NCL look
# The three backgrounds of the NCL script: the default; colour fill with a height scale in thousands of feet; and °C with heights in km.

# %%
fig, ax = ncl_skewt("Default Skew-T")
fig.savefig(FIG / "skewt_1_ncl_1.png")

fig, ax = ncl_skewt("USAF Skew T, Log(p); DOD-WPC 9-16-1", color_fill=True, height_scale=True)
fig.savefig(FIG / "skewt_1_ncl_2.png")

fig, ax = ncl_skewt("Centigrade - Meters", color_fill=True, height_scale=True, height_ft=False, fahrenheit=False)
fig.savefig(FIG / "skewt_1_ncl_3.png")

# %% [markdown]
# ## Plot 2: a better version
# - **A real log-pressure axis in natural units.** MetPy's `SkewT` skews the x axis with a transform, so data are plotted as (T in °C,
#   p in hPa) with no conversion functions, and the y axis is log p.
# - **A key.** On the NCL chart the moist adiabats and the mixing-ratio lines are both green and told apart only by dashes, and the
#   numbers on the isotherms (°C) differ from those on the axis (°F). Here each family has its own colour and a legend entry, and all
#   temperatures are read from one axis.
# - **Both scales, without a second chart.** °F sits on a secondary axis below °C, and the right axis gives the standard-atmosphere height
#   in km, from one formula that inverts exactly.

# %%
def p2z(p):                                           # standard-atmosphere height (km) of pressure p (hPa), and its inverse
    return 44.3308 * (1 - (np.asarray(p, float) / 1013.25) ** 0.190263)


def z2p(z):
    return 1013.25 * (1 - np.asarray(z, float) / 44.3308) ** (1 / 0.190263)


fig = plt.figure(figsize=(7.5, 7.4))
skew = SkewT(fig, rotation=45, rect=(0.12, 0.17, 0.72, 0.76))
skew.ax.set_ylim(1050, 100)
skew.ax.set_xlim(-40, 50)
skew.plot_dry_adiabats(t0=np.arange(-30, 171, 10) * units.degC, colors="#b07c4f", alpha=0.6, linewidths=0.9, linestyles="-")
skew.plot_moist_adiabats(t0=np.arange(8, 33, 4) * units.degC, colors="#2a9d3c", alpha=0.7, linewidths=0.9, linestyles="-")
skew.plot_mixing_lines(mixing_ratio=np.array([1, 2, 3, 5, 8, 12, 20])[:, None] / 1000 * units(""),
                       pressure=np.arange(1000, 399, -50) * units.hPa, colors="#2b6cb0", linestyles="--", linewidths=0.9)
skew.ax.axvline(0, color="#7a3fb0", lw=1.3)
for t0 in np.arange(-40, 51, 10):
    skew.ax.axvline(t0, color="0.75", lw=0.6, zorder=0)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
fax = skew.ax.secondary_xaxis(-0.09, functions=(lambda c: c * 9 / 5 + 32, lambda f: (f - 32) * 5 / 9))
fax.set_xlabel("Temperature (°F)")
zax = skew.ax.secondary_yaxis(1.0, functions=(p2z, z2p))
zax.set_yticks(np.arange(0, 17, 2))
zax.yaxis.set_major_formatter(plt.FormatStrFormatter("%d"))
zax.yaxis.set_minor_locator(plt.NullLocator())
zax.set_ylabel("Standard-atmosphere height (km)")
handles = [plt.Line2D([], [], color="#b07c4f", label="dry adiabat (θ, every 10 °C)"),
           plt.Line2D([], [], color="#2a9d3c", label="moist adiabat (θw, every 4 °C)"),
           plt.Line2D([], [], color="#2b6cb0", ls="--", label="saturation mixing ratio (g/kg)"),
           plt.Line2D([], [], color="#7a3fb0", label="0 °C isotherm")]
skew.ax.legend(handles=handles, loc="upper left", fontsize=8.5, framealpha=0.95)
skew.ax.set_title("Skew-T, log p background", loc="left", fontweight="bold")
fig.savefig(FIG / "skewt_1_better.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `skewT_BackGround(wks, opts)` → `hackn.skewt.background(ax, ...)`; `DrawColAreaFill` → `color_fill`, `DrawHeightScale` →
#   `height_scale`, `DrawHeightScaleFt` → `height_ft`, `DrawFahrenheit` → `fahrenheit`.
# - NCL fills the bands with polygons cut by hand at the chart's corners (several special cases in the code). In matplotlib each band is a
#   plain parallelogram clipped by the chart outline: `patch.set_clip_path(frame)`.
# - NCL maps heights to pressures with `ftcurv` (a tension spline) through a standard-atmosphere table; `scipy.interpolate.CubicSpline`
#   through the same table gives the same marks.
# - In MetPy: `SkewT(fig, rotation=45)`, `plot_dry_adiabats`, `plot_moist_adiabats`, `plot_mixing_lines`; `secondary_xaxis` and
#   `secondary_yaxis` add the °F and height scales.
