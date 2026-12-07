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
# # xy_3: profile plot, reversed axis, dash patterns
#
# Python version of NCL's [`xy_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_3.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Plotting a vertical profile with the y axis reversed (`trYReverse`)
# - Choosing and defining line dash patterns
#
# One column of zonal wind `U` from a CAM history file (lat 30N, lon 0, all levels). Tiers: xarray → numpy. A single
# column is not a grid, so there is no UXarray tier.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# %% [markdown]
# ## Data and tiers
# NCL's `u(0,:,{30},{0})` picks time 0, all levels, the latitude *nearest* 30 and longitude 0.
# `sel(..., method="nearest")` is the xarray equivalent (on this grid that is 29.3N and lon 0 exactly).

# %%
ds = open_dataset("atmos.nc", decode_times=False)
u_xr = ds["U"].isel(time=0).sel(lat=30, lon=0, method="nearest")
lev = ds["lev"].values
print("latitude used:", float(u_xr["lat"]))

i, j = np.abs(ds["lat"].values - 30).argmin(), np.abs(ds["lon"].values - 0).argmin()
u_np = ds["U"].values[0, :, i, j]
np.testing.assert_array_equal(u_xr.values, u_np)

# %% [markdown]
# ## Plot 1: NCL look
# NCL's dash pattern 15 is a long-dash/dot style. A matplotlib dash is `(offset, (on, off, ...))` in units of line
# width; NCL's `$$$$______` string (`$` = drawn, `_` = gap) becomes `(4, 6)` here.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(u_np, lev, color="black", dashes=(6, 2, 1, 2))
    ax.invert_yaxis()
    ncl_titles(ax, main="Profile Plot")
    fig.savefig(FIG / "xy_3_ncl_a.png")

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(u_np, lev, color="blue", lw=4, dashes=(4 / 4, 6 / 4))   # lw=4, so the pattern is in units of 4 pt
    ax.invert_yaxis()
    ncl_titles(ax, main="Make your own dash pattern")
    fig.savefig(FIG / "xy_3_ncl_b.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Pressure is plotted on a log axis.** Equal distances in `lev` are not equal distances in the atmosphere;
#   a log-pressure axis (roughly height) gives the stratosphere the space it deserves.
# - A solid line; dashes carry no information with a single curve.
# - Axis labels with units, and a zero line for the sign of the wind. No frame.

# %%
fig, ax = plt.subplots(figsize=(4.5, 5), layout="constrained")
ax.plot(u_np, lev, color="#0072B2", lw=1.8)
ax.axvline(0, color="0.6", lw=0.8)
ax.set_yscale("log")
ax.set_ylim(1000, lev.min())
ax.set_yticks([1000, 500, 200, 100, 50, 20, 10, 5], ["1000", "500", "200", "100", "50", "20", "10", "5"])
ax.minorticks_off()
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set(xlabel=f"U ({ds['U'].attrs.get('units', 'm/s')})", ylabel="Pressure (hPa)")
ax.set_title(f"Zonal wind at {float(u_xr['lat']):.1f}°N, 0°E", loc="left", fontweight="bold")
fig.savefig(FIG / "xy_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `trYReverse` → `ax.invert_yaxis()`. Because `lev` already decreases upward, a log axis plus `set_ylim(1000, top)` does the same.
# - `xyDashPatterns = 15` has no numeric match in matplotlib: use `linestyle=` names or `dashes=`; NCL's custom `$`/`_` strings translate directly to on/off lengths.
