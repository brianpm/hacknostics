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
# # skewt_8: four skew-T plots placed by hand, with wind barbs
#
# Python version of NCL's [`skewt_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_8.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Placing skew-T plots on the page by hand (`vpXF`, `vpYF`, `vpWidthF`, `vpHeightF`) so that wind barbs can be drawn
# - Switching axis titles on and off per plot (`tiXAxisString`, `tiYAxisString`), and °F or °C per plot (`DrawFahrenheit`)
# - Smaller fonts for small plots (`tmXBLabelFontHeightF`, `tiMainFontHeightF`)
#
# **About the NCL look.** NCL's skew-T comes from `skewt_func.ncl`. It does not use a log-pressure axis: it maps pressure and temperature
# to a flat plane, `y = 132.182 − 44.061 log10(p)` and `x = 0.54 T + 0.90692 y`, and draws the USAF chart (form DOD-WPC 9-16-1) there.
# `hackn.skewt` ports `skewT_BackGround` and `skewT_PlotData` to matplotlib in the same plane, with keywords named after the NCL options,
# so the NCL-look cells stay short. The better plots use MetPy's `SkewT`, which is what to use in new work.
#
# `sounding.testdata` is the 30-level tropical sounding of skewt_2; as there, NCL adds 2 °C to the temperature "for demo purposes".
# **The winds are made up**, as in skewt_2: speed rising evenly from 0 to 150 and direction from 0 to 360°, plus four invented "pibal"
# reports at heights given in feet. Tiers: SciPy → numpy → MetPy.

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
wspd = np.linspace(0, 150, len(p))
wdir = np.linspace(0, 360, len(p))
hght = np.array([1000.0, 3000, 7000, 25000]) / 3.208  # NCL's "hgt in M"
hspd = np.array([50.0, 27, 123, 13])
hdir = np.array([95.0, 185, 275, 355])

# %% [markdown]
# ## Tiers: where do the pibal reports go?
# A pibal gives winds at heights, but the chart's vertical axis is pressure. NCL maps the heights to pressure with `ftcurv`, a spline through
# the sounding's (height, pressure) pairs. Three ways: a cubic spline (SciPy, as NCL), linear interpolation in log p (numpy; pressure
# falls off nearly exponentially with height), and the U.S. standard atmosphere (MetPy), which ignores the sounding.
#
# NCL also converts feet to metres by dividing by 3.208; the factor is 3.2808. The last column shows where the reports should go.

# %%
from scipy.interpolate import CubicSpline

p_spline = CubicSpline(z, p)(hght)                                                    # SciPy, like NCL's ftcurv
p_loglin = np.exp(np.interp(hght, z, np.log(p)))                                      # numpy
p_std = mpcalc.height_to_pressure_std(hght * units.m).m                               # MetPy
p_right = np.exp(np.interp(hght * 3.208 / 3.2808, z, np.log(p)))                     # with the right factor
np.testing.assert_allclose(p_spline, p_loglin, rtol=0.01)
print(pd.DataFrame({"feet": [1000, 3000, 7000, 25000], "metres (NCL)": hght, "spline": p_spline, "log-linear": p_loglin,
                    "std atmosphere": p_std, "log-linear, 3.2808": p_right}).round(1))

# %% [markdown]
# Spline and log-linear interpolation agree to within 1 hPa. The standard atmosphere puts the upper reports too high (24 hPa too low a
# pressure at 25,000 ft): this tropical column is warmer than standard, so a given height lies at a higher pressure. The wrong factor
# moves the 25,000 ft report by 9 hPa, about the length of a barb.

# %% [markdown]
# ## Plot 1: NCL look
# Four copies on a 2 × 2 page: °F on the left, °C on the right; the x title only on the bottom row and the y title only on the left column.

# %%
from hackn.skewt import background

fig, axs = plt.subplots(2, 2, figsize=(10, 10.5))
fig.subplots_adjust(left=0.08, right=0.95, top=0.93, bottom=0.06, wspace=0.32, hspace=0.3)
for k, ax in enumerate(axs.flat):
    fahr = k % 2 == 0
    xlabel = ("Temperature (F)" if fahr else "Temperature (C)") if k >= 2 else ""
    ylabel = "P (hPa)" if fahr else ""
    background(ax, f"Raob Data: {k + 1}", color_fill=True, fahrenheit=fahr, xlabel=xlabel, ylabel=ylabel, label_size=8,
               title_size=14, title_x=0.5)
    plot_data(ax, p, tc, tdc, z, wspd, wdir, height_winds=(hght, hspd, hdir), lw=2, info_size=7, z_size=8, barb_length=5)
fig.savefig(FIG / "skewt_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# Four identical charts use a 2 × 2 page to show one picture. The same page can instead show four views of the sounding that a skew-T
# alone does not make easy to read, all against one shared pressure axis:
# - **the skew-T** itself (°C), with the surface parcel;
# - **relative humidity**: the dry layer above 200 hPa and the moist boundary layer are plain at once;
# - **potential temperature θ and equivalent potential temperature θe**: θe falls from 366 K at the surface to 338 K at 700 hPa, which marks
#   that layer as potentially unstable;
# - **mixing ratio**, which falls to a third of its surface value (21 g/kg) by 700 hPa, about 3 km up.
#
# The made-up winds are left out.

# %%
rh = mpcalc.relative_humidity_from_dewpoint(T, Td).to("percent").m
theta = mpcalc.potential_temperature(P, T).m
theta_e = mpcalc.equivalent_potential_temperature(P, T, Td).m
mixr = mpcalc.mixing_ratio_from_relative_humidity(P, T, rh / 100 * units("")).to("g/kg").m
prof = mpcalc.parcel_profile(P, T[0], Td[0])

fig = plt.figure(figsize=(12, 6.2))
skew = SkewT(fig, rotation=45, rect=(0.06, 0.1, 0.36, 0.78), aspect="auto")
skew.ax.set_ylim(1050, 100)
skew.ax.set_xlim(-40, 45)
skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.25, linewidths=0.6)
skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.25, linewidths=0.6)
skew.plot(P, T, color="#c0392b", lw=2, label="T (+2 °C)")
skew.plot(P, Td, color="#1f6fb2", lw=2, label="Td")
skew.plot(P, prof.to("degC"), color="k", lw=1.1, ls="--", label="surface parcel")
skew.ax.legend(loc="lower left", fontsize=8)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
skew.ax.set_title("Skew-T", loc="left", fontweight="bold")
panels = [("Relative humidity (%)", [(rh, "#1f6fb2", "RH")], (0, 100)),
          ("θ and θe (K)", [(theta, "#b07c4f", "θ"), (theta_e, "#7a3fb0", "θe")], (295, 395)),
          ("Mixing ratio (g/kg)", [(mixr, "#2a9d3c", "w")], (0, 25))]
x0 = 0.5
for title, curves, xlim in panels:
    ax = fig.add_axes((x0, 0.1, 0.15, 0.78), sharey=skew.ax)
    for v, c, lab in curves:
        ax.plot(v, P.m, color=c, lw=2, label=lab)
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(plt.MaxNLocator(4, prune="upper"))
    ax.grid(alpha=0.4)
    ax.tick_params(labelleft=False)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=10)
    if len(curves) > 1:
        ax.legend(fontsize=8, loc="upper left")
    x0 += 0.165
fig.suptitle("Tropical test sounding: four views on one pressure axis", x=0.06, ha="left", fontweight="bold", fontsize=13)
fig.savefig(FIG / "skewt_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL places each chart with `vpXF`/`vpYF`/`vpWidthF`/`vpHeightF` because `gsn_panel` cannot carry the `wmbarb` wind barbs. In
#   matplotlib a `plt.subplots(2, 2)` grid or `fig.add_axes(rect)` both work, barbs included.
# - `tiXAxisString = ""` → `xlabel=""`; the font-height resources → `label_size`, `title_size`, `info_size`.
# - `ftcurv(Z, P, height)` → `scipy.interpolate.CubicSpline(z, p)(height)`.
# - `sharey=skew.ax` gives the side panels the skew-T's log-pressure axis.
