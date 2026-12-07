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
# # xy_30: an irregular y axis
#
# Python version of NCL's [`xy_30.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_30.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Plotting a profile on a linear axis and then on an axis whose tick values are equally spaced
#
# A wind profile from `atmos.nc` near 30N, 0E. Tiers: xarray / numpy.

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

ds = open_dataset("atmos.nc", decode_times=False)
prof = ds["U"].isel(time=0).sel(lat=30, lon=0, method="nearest").load()
lev, u = prof.lev.values, prof.values
ypts = np.array([0, 50, 100, 150, 200, 300, 400, 600, 800, 1000.0])

# %% [markdown]
# ## Tiers
# The nearest column.

# %%
j, i = np.abs(ds.lat.values - 30).argmin(), np.abs(ds.lon.values - 0).argmin()
np.testing.assert_array_equal(ds["U"].values[0, :, j, i], u)
print(u.min(), u.max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.5), layout="constrained")
    for ax, title in zip(axs, ["Linear Y axis", "Irregular Y axis"]):
        ax.plot(u, lev, color="black")
        ax.set_title(title)
    axs[0].invert_yaxis()
    forward = lambda y: np.interp(y, ypts, np.arange(len(ypts)))
    axs[1].set_yscale("function", functions=(forward, lambda s: np.interp(s, np.arange(len(ypts)), ypts)))
    axs[1].set_ylim(1000, 0)
    axs[1].set_yticks(ypts)
    axs[1].minorticks_off()
    fig.savefig(FIG / "xy_30_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A log pressure axis is the physically meaningful version of the irregular one: equal steps are roughly equal heights.

# %%
fig, ax = plt.subplots(figsize=(4.5, 5.5), layout="constrained")
ax.semilogy(u, lev, "o-", color="#0072B2", ms=3)
ax.set_ylim(lev.max(), lev.min())
ax.set_yticks([1000, 500, 200, 100, 50, 10], ["1000", "500", "200", "100", "50", "10"])
ax.minorticks_off()
ax.set(xlabel="Zonal wind (m s⁻¹)", ylabel="Model level (hPa, nominal)")
clean(ax)
fig.savefig(FIG / "xy_30_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `trYAxisType = "IrregularAxis"` → a `function` scale built from `np.interp`.
