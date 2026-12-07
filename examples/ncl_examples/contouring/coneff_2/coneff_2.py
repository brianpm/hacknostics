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
# # coneff_2: colour fill with a thick zero contour
#
# Python version of NCL's [`coneff_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/coneff_2.ncl)
# (gallery page: [Contour Effects](https://www.ncl.ucar.edu/Applications/coneff.shtml)).
#
# **Concepts illustrated**
# - Filled Hovmöller using `BlAqGrYeOrReVi200` and a zero line 3.5 wide
#
# 200 hPa velocity potential. Tiers: xarray → numpy.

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

from hackn.contour import lines, nice_levels, pressure_axis, shade

ds = open_dataset("chi200_ud_smooth.nc", decode_times=False)
chi = (ds["CHI"] / 1e6).sel(lon=slice(100, 220)).load()
x, t, z = chi.lon.values, chi.time.values, chi.values

# %% [markdown]
# ## Tiers
# `time × longitude` data: xarray and numpy.

# %%
np.testing.assert_allclose(z, ds["CHI"].sel(lon=chi.lon).values / 1e6)
print(z.shape, z.min().round(1), z.max().round(1))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = nice_levels(z, 2)
    fig, ax = plt.subplots(figsize=(6.5, 7), layout="constrained")
    cf = ax.contourf(x, t, z, levels=levels, cmap=cmaps.BlAqGrYeOrReVi200, extend="both")
    lines(ax, x, t, z, levels, zero_width=3.5)
    ax.xaxis.set_major_formatter(lon_formatter())
    ncl_titles(ax, main="Pacific Region", left="Velocity Potential", right="1e6 m2/s")
    fig.colorbar(cf, ax=ax, orientation="horizontal")
    fig.savefig(FIG / "coneff_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Diverging colours make the thick zero line unnecessary: the colour change is the zero.

# %%
fig, ax = plt.subplots(figsize=(6, 7), layout="constrained")
cf = ax.contourf(x, t, z, levels=np.linspace(-10, 10, 11), cmap="RdBu_r", extend="both")
ax.invert_yaxis()
ax.xaxis.set_major_formatter(lon_formatter())
ax.set(ylabel="Day")
ax.set_title("200 hPa velocity potential", loc="left", fontweight="bold")
fig.colorbar(cf, ax=ax, label="10⁶ m² s⁻¹")
fig.savefig(FIG / "coneff_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnContourZeroLineThicknessF` → per-level `linewidths`.
