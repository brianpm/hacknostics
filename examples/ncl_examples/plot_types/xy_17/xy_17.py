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
# # xy_17: fill the area between two curves
#
# Python version of NCL's [`xy_17.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_17.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Filling between two curves, one colour where the first is above the second and another where it is below
#   (`gsnXYAboveFillColors`, `gsnXYBelowFillColors`)
#
# Zonal wind from `uv300.nc` against latitude, at 82E and 69W. Tiers: xarray → numpy.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from hackn.data import open_dataset
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("uv300.nc")
lat = ds["lat"].values

# %% [markdown]
# ## Tiers
# NCL's `u(0,:,{82})` and `u(0,:,{-69})`. This file's longitudes run -180..177, so -69 is a valid coordinate.

# %%
u = ds["U"].isel(time=0)
a_xr, b_xr = u.sel(lon=82, method="nearest").values, u.sel(lon=-69, method="nearest").values

lon = ds["lon"].values
U = ds["U"].values[0]
a_np, b_np = U[:, np.abs(lon - 82).argmin()], U[:, np.abs(lon + 69).argmin()]
np.testing.assert_array_equal(a_xr, a_np)
np.testing.assert_array_equal(b_xr, b_np)

# %% [markdown]
# ## Plot 1: NCL look
# `fill_between(where=...)` with `interpolate=True` so the colour changes exactly where the curves cross.

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.fill_between(lat, a_np, b_np, where=a_np >= b_np, color="red", interpolate=True, lw=0)
    ax.fill_between(lat, a_np, b_np, where=a_np <= b_np, color="green", interpolate=True, lw=0)
    ax.plot(lat, a_np, color="black")
    ax.plot(lat, b_np, color="black")
    ax.xaxis.set_major_formatter(lat_formatter())
    ncl_titles(ax, main="Filled XY plot")
    fig.savefig(FIG / "xy_17_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Red/green is unreadable for about 1 in 12 men.** A blue/orange pair, lightened, keeps the sign of the difference.
# - The curves are labelled directly, so the reader does not need a caption to know which is which.
# - Lines in the same hue as their fills; no frame.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.fill_between(lat, a_np, b_np, where=a_np >= b_np, color="#fdd0a2", interpolate=True, lw=0)
ax.fill_between(lat, a_np, b_np, where=a_np <= b_np, color="#c6dbef", interpolate=True, lw=0)
ax.plot(lat, a_np, color="#d94801", lw=1.5)
ax.plot(lat, b_np, color="#08519c", lw=1.5)
i = a_np.argmax()
ax.annotate("82°E", (lat[i], a_np[i]), xytext=(6, 0), textcoords="offset points", color="#d94801")
j = b_np.argmax()
ax.annotate("69°W", (lat[j], b_np[j]), xytext=(6, 0), textcoords="offset points", color="#08519c")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.xaxis.set_major_formatter(lat_formatter())
ax.set(xlabel="Latitude", ylabel="U at 300 hPa (m/s)")
fig.savefig(FIG / "xy_17_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnXYAboveFillColors` / `gsnXYBelowFillColors` → two `fill_between` calls with `where=` conditions.
# - Without `interpolate=True`, the fill stops at the last sample before a crossing and leaves a visible gap.
