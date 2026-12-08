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
# # skewt_3: a rawinsonde sounding, all barbs and thinned barbs
#
# Python version of NCL's [`skewt_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/skewt_3.ncl)
# (gallery page: [Skew-T](https://www.ncl.ucar.edu/Applications/skewt.shtml)).
#
# **Concepts illustrated**
# - Plotting a full radiosonde ascent on a skew-T (`skewT_PlotData`)
# - Thinning the wind barbs (`Wthin = 3` draws every third level)
# - A °C temperature axis (`DrawFahrenheit = False`)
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
# Tiers: MetPy → numpy → pandas.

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
path = fetch("sounding_ATS.dat")
d = np.loadtxt(path)
df = pd.read_csv(path, sep=r"\s+", header=None, names=["p", "tc", "tdc", "rh", "z", "wspd", "wdir"])
np.testing.assert_allclose(d, df.to_numpy())
p, tc, tdc, rh, z, wspd, wdir = d.T
rh_mp = mpcalc.relative_humidity_from_dewpoint(tc * units.degC, tdc * units.degC).to("percent").m
print(f"{len(p)} levels, {p[0]:.0f} to {p[-1]:.0f} hPa; column 4 vs RH from T and Td: max difference {np.abs(rh - rh_mp).max():.1f} %")

# %% [markdown]
# ## Tiers: wind components, and how uneven "every third level" is
# Barbs need (u, v); the file has speed and the direction the wind blows from. Then the thinning: `Wthin = 3` keeps every third
# *level*, but radiosonde levels are not evenly spaced, so the gaps between kept barbs vary.

# %%
u_mp, v_mp = mpcalc.wind_components(wspd * units.knots, wdir * units.deg)        # MetPy
rad = np.deg2rad(wdir)                                                           # numpy
u_np, v_np = -wspd * np.sin(rad), -wspd * np.cos(rad)
df["u"] = -df.wspd * np.sin(np.deg2rad(df.wdir))                                  # pandas
df["v"] = -df.wspd * np.cos(np.deg2rad(df.wdir))
np.testing.assert_allclose(u_mp.m, u_np, atol=1e-9)
np.testing.assert_allclose(v_mp.m, df.v, atol=1e-9)

gap_all = -np.diff(p)
gap_3 = -np.diff(p[::3])
print(f"spacing of all levels: {gap_all.min():.1f} to {gap_all.max():.1f} hPa")
print(f"spacing of every third level: {gap_3.min():.1f} to {gap_3.max():.1f} hPa")

# %% [markdown]
# The line NCL prints under the title, against NCL's gallery figure. The sounding starts at 846 hPa, above 850, so the Showalter index
# (a parcel lifted from 850 hPa) needs values extrapolated below the first level; MetPy's `showalter_index` refuses, and
# `hackn.skewt.showalter` extrapolates linearly in log p. NCL extrapolates differently and gets 6 rather than 4: an index computed outside
# the data is not worth quoting.

# %%
from hackn.skewt import thermo_info

info = thermo_info(p, tc, tdc)
print(pd.DataFrame({"NCL gallery": [653, 0, 6, 1, 0],
                    "MetPy / hackn": [info["plcl"], info["tlcl"], info["shox"], info["pwat"], info["cape"]]},
                   index=["Plcl (hPa)", "Tlcl (°C)", "Showalter", "Pwat (cm)", "CAPE (J/kg)"]).round(1))

# %% [markdown]
# ## Plot 1: NCL look
# First NCL's defaults (°F, and `Wthin = 2`, which already skips every other level), then °C with every third level.

# %%
fig, ax = ncl_skewt("ATS Rawindsonde: default dataOpts", color_fill=True)
plot_data(ax, p, tc, tdc, z, wspd, wdir)
fig.savefig(FIG / "skewt_3_ncl_1.png")

fig, ax = ncl_skewt("ATS Rawindsonde: degC + Thin wind", color_fill=True, fahrenheit=False)
plot_data(ax, p, tc, tdc, z, wspd, wdir, wthin=3)
fig.savefig(FIG / "skewt_3_ncl_2.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Barbs thinned by pressure, not by level count**: the level nearest each multiple of 50 hPa, so the barbs are evenly spaced however
#   the instrument reported.
# - **A hodograph** of the full wind profile, coloured by height above the station. It shows at a glance what the column of barbs
#   spreads over the whole page: apart from a light wind at the ground, the wind is from the north to north-west all the way up (the
#   points cluster in the south-east quadrant), strongest, about 30, some 3 km above the station (550–600 hPa).
# - **The chart starts at the station.** The NCL chart always spans 1050 to 100 hPa, so this ascent, which begins at 846 hPa and ends at
#   213 hPa, fills about two thirds of it.

# %%
from metpy.plots import Hodograph
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

P, T, Td = p * units.hPa, tc * units.degC, tdc * units.degC
targets = np.arange(850, 200, -50)
keep = np.unique([np.abs(p - t).argmin() for t in targets if np.abs(p - t).min() < 10])

fig = plt.figure(figsize=(9, 7.5))
skew = SkewT(fig, rotation=45, rect=(0.08, 0.08, 0.6, 0.85))
skew.ax.set_ylim(870, 200)
skew.ax.set_xlim(-30, 40)
skew.plot_dry_adiabats(colors="#b07c4f", alpha=0.3, linewidths=0.7)
skew.plot_moist_adiabats(colors="#2a9d3c", alpha=0.3, linewidths=0.7)
skew.plot_mixing_lines(colors="#2b6cb0", alpha=0.35, linewidths=0.7)
skew.plot(P, T, color="#c0392b", lw=2.2, label="temperature")
skew.plot(P, Td, color="#1f6fb2", lw=2.2, label="dew point")
skew.plot_barbs(P[keep], u_mp[keep], v_mp[keep], xloc=1.06, length=5.5)
skew.ax.set_xlabel("Temperature (°C)")
skew.ax.set_ylabel("Pressure (hPa)")
skew.ax.legend(loc="lower left", fontsize=9)
skew.ax.set_title("ATS rawinsonde ascent", loc="left", fontweight="bold")

hax = fig.add_axes((0.74, 0.5, 0.24, 0.3))
h = Hodograph(hax, component_range=float(np.ceil(wspd.max() / 10) * 10))
h.add_grid(increment=10, lw=0.6)
zrel = z - z[0]
lc = h.plot_colormapped(u_mp, v_mp, zrel / 1000, cmap="viridis", lw=2)
cb = fig.colorbar(lc, ax=hax, orientation="horizontal", pad=0.18, fraction=0.05, shrink=0.8)
cb.set_label("km above the station", fontsize=8.5)
hax.set_title("Hodograph (file units)", fontsize=10)
hax.tick_params(labelsize=7.5)
fig.text(0.74, 0.32, "Barbs: the level nearest every\n50 hPa (file units, drawn as knots)", fontsize=8.5, color="0.3", va="top")
fig.savefig(FIG / "skewt_3_better.png", dpi=150, bbox_inches="tight")

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `dataOpts@Wthin = 3` → `plot_data(..., wthin=3)`; NCL's default is `Wthin = 2`, not 1, so its default plot skips every other level.
# - `skewtOpts@DrawFahrenheit = False` → `background(..., fahrenheit=False)`.
# - MetPy: `SkewT.plot_barbs(p, u, v, xloc=...)` puts the barbs in a column to the right of the chart; `metpy.plots.Hodograph` with
#   `plot_colormapped` draws the hodograph.
