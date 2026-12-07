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
# # xy_37: markers and lines on a grey plot area
#
# Python version of NCL's [`xy_37.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_37.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Grey background with white gridlines, lines with markers
#
# Zonal wind at three longitudes from `uv300.nc`. Tiers: xarray / numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

import polars as pl
from scipy import stats

from hackn.ncl_style import ncl_titles
rng = np.random.default_rng(1)          # NCL's random_* cannot be reproduced


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

ds = open_dataset("uv300.nc", decode_times=False)
cols = ds["U"].isel(time=0).sel(lon=[82, 0, -69], method="nearest").load()
lat = cols.lat.values

# %% [markdown]
# ## Tiers
# Nearest-longitude selection.

# %%
idx = [int(np.abs(ds.lon.values - v).argmin()) for v in (82, 0, -69)]
np.testing.assert_array_equal(ds["U"].values[0][:, idx], cols.values)
print([round(float(v), 1) for v in cols.lon])

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.set_facecolor("0.7")
    ax.grid(color="white")
    for i, (m, color) in enumerate(zip(["+", "x", "o"], ["blue", "red", "green"])):
        ax.plot(lat, cols.values[:, i], marker=m, color="black", mec=color, mfc=color, lw=2)
    ax.set_title("Plot area filled in gray")
    ax.xaxis.set_major_formatter(lat_formatter())
    fig.savefig(FIG / "xy_37_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - White background, no markers (64 points make a smooth line), labels at the curve ends.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for i, color in enumerate(["#0072B2", "#D55E00", "#009E73"]):
    ax.plot(lat, cols.values[:, i], color=color, label=f"{abs(float(cols.lon[i])):.0f}°{'W' if cols.lon[i] < 0 else 'E'}")
ax.axhline(0, color="0.8", lw=0.8)
ax.xaxis.set_major_formatter(lat_formatter())
ax.set(ylabel="Zonal wind (m s⁻¹)", xlim=(-90, 90))
ax.legend(frameon=False)
clean(ax)
fig.savefig(FIG / "xy_37_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `fill_xy_plot_area` (a polygon behind the data) → `ax.set_facecolor`.
