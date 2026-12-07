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
# # barb_4: a wind profile as barbs coloured by speed
#
# Python version of NCL's [`barb_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/barb_4.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Wind barbs in a time-height section (not on a map), coloured by wind speed in explicit bins
# - A log-pressure axis drawn by overlaying a `logLinPlot`, with the y axis reversed
#
# `windbarb.nc` has u and v for 12 times at 17 pressure levels (1000 to 10 hPa). Tiers: xarray → numpy only: a (time, level) section has no spherical mesh, so there is no UXarray tier.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import match_height, to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()
import matplotlib.colors as mcolors

ds = open_dataset("windbarb.nc", decode_times=False)
u, v = ds["U"], ds["V"]
wspd = np.sqrt(u**2 + v**2)
print(dict(u.sizes), f"speed up to {float(wspd.max()):.1f}; levels {ds.lev.values}")

# %% [markdown]
# ## Tiers
# The wind speed `sqrt(u^2 + v^2)` that colours the barbs, and its mean over the 12 times at each level.

# %%
mean_xr = wspd.mean("time")
mean_np = np.sqrt(u.values.astype("float64") ** 2 + v.values.astype("float64") ** 2).mean(axis=0)
np.testing.assert_allclose(mean_xr.values, mean_np, rtol=1e-5)
jet = ds.lev.values[int(mean_xr.argmax())]
print(f"strongest time-mean wind: {float(mean_xr.max()):.1f} at {jet:g} hPa")

# %% [markdown]
# ## Plot 1: NCL look
# The levels are 5 to 65 by 5 (13 levels, 14 colours); the colours are rows 20, 30, 40, 45, 50, ..., 95 of the 100-row `WhBlGrYeRe` table, as `vcLevelColors` indexes the colormap NCL has installed
# with `gsn_define_colormap`. I took those as zero-based rows of the table (not checked against NCL's own offset for the background and foreground entries). The pressure axis is logarithmic and reversed.

# %%
rows = [20, 30, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95]
cmap = mcolors.ListedColormap(np.asarray(cmaps.WhBlGrYeRe.colors)[rows])
bounds = np.arange(5, 66, 5)
norm = mcolors.BoundaryNorm(bounds, cmap.N, extend="max")
T, P = np.meshgrid(ds.time.values, ds.lev.values)
uu, vv, ss = u.values.T, v.values.T, wspd.values.T          # (lev, time) as in NCL's u(lev|:,time|:)
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    b = ax.barbs(T, P, uu, vv, ss, cmap=cmap, norm=norm, length=6.5, linewidth=1.5)
    ax.set_yscale("log"); ax.set_ylim(1300, 8); ax.set_xlim(0, 13)
    ax.set_yticks([1000, 500, 200, 100, 50, 20, 10]); ax.set_yticklabels(["1000", "500", "200", "100", "50", "20", "10"])
    ax.minorticks_off()
    ncl_titles(ax, main="Wind Profile")
    fig.colorbar(b, ax=ax, orientation="vertical", shrink=0.8, pad=0.03, ticks=bounds)
    fig.savefig(FIG / "barb_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Speed as shading underneath, barbs for direction**, as in the map examples. Colouring thin barbs by 14 bins makes the jet near 200 hPa hard to spot; the filled field makes it obvious.
# - **Labelled axes**: pressure in hPa on a log axis, time as the step number; a sequential colour map (`YlGnBu`) in place of the rainbow-like table.
# - Barbs in black with a white halo for legibility on dark shading, and centred on their grid cell (`pivot="middle"`); matplotlib's default (used in the NCL-look plot) puts the barb's tip on the point so the barbs hang to one side of their level and time, and I did not check where NCL's `WindBarb` glyph is anchored.

# %%
import matplotlib.patheffects as pe
fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
pm = ax.pcolormesh(ds.time.values, ds.lev.values, wspd.values.T, cmap="YlGnBu", shading="nearest")
bb = ax.barbs(T, P, uu, vv, length=6.5, linewidth=1.3, color="black", pivot="middle")
bb.set_path_effects([pe.withStroke(linewidth=2.8, foreground="white")])
ax.set_yscale("log"); ax.set_ylim(1300, 8)
ax.set_yticks([1000, 500, 200, 100, 50, 20, 10]); ax.set_yticklabels(["1000", "500", "200", "100", "50", "20", "10"]); ax.minorticks_off()
ax.set_xlabel("Time step"); ax.set_ylabel("Pressure (hPa)")
ax.set_title("Wind speed (shading) and barbs", loc="left", fontweight="bold")
fig.colorbar(pm, ax=ax, label="Wind speed (m/s, assumed)")
fig.savefig(FIG / "barb_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs a `logLinPlot` overlay to get a log y axis on a vector plot; matplotlib just uses `set_yscale("log")`.
# - `u(lev|:,time|:)` (reordering to level, time) is the transpose of the file's (time, level) array.
# - `vcMapDirection = False` (do not rotate the vectors for a map) is automatic here: the barbs are drawn in data components on a plain axes. Whether the barbs should be turned by the axis aspect, as a wind profile is not a map, is the usual convention and what is done.
# - The file does not state the wind units; the better plot labels them "assumed m/s".
