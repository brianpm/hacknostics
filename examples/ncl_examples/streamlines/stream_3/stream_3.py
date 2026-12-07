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
# # stream_3: coloured streamlines over a region
#
# Python version of NCL's [`stream_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/stream_3.ncl)
# (gallery page: [Streamlines](https://www.ncl.ucar.edu/Applications/stream.shtml)).
#
# **Concepts illustrated**
# - Orange, thicker streamlines over 150W-20E
#
# Wind from `uvt.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("uvt.nc", decode_times=False)
u, v = ds["U"].isel(time=0, lev=0).load(), ds["V"].isel(time=0, lev=0).load()
x, y, uc = cyclic(u)
vc = cyclic(v)[2]

# %% [markdown]
# ## Tiers
# Streamline integration needs a regular grid, so the three libraries compute the wind speed.

# %%
spd = np.hypot(u.values, v.values)
np.testing.assert_allclose(np.sqrt(to_ux(u)**2 + to_ux(v)**2).values, spd.ravel(), rtol=1e-5)
np.testing.assert_allclose(np.hypot(u, v).values, spd, rtol=1e-6)
print("max speed", spd.max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw=dict(projection=PC), layout="constrained")
    geo(ax, extent=[-150, 20, -90, 90], lon_step=30)
    ax.streamplot(x, y, uc, vc, transform=PC, color="orange", linewidth=1.5, density=3, arrowsize=1)
    fig.savefig(FIG / "stream_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A dark line on a pale map; orange on grey has too little contrast.

# %%
fig, ax = plt.subplots(figsize=(8, 7), subplot_kw=dict(projection=PC), layout="constrained")
ax.set_extent([-150, 20, -90, 90], PC)
ax.add_feature(cfeature.LAND, facecolor="#efece6")
ax.streamplot(x, y, uc, vc, transform=PC, color="#08519c", linewidth=0.3 + 1.8 * np.hypot(uc, vc) / np.hypot(uc, vc).max(), density=2.5, arrowsize=0.7)
ax.spines["geo"].set_visible(False)
fig.savefig(FIG / "stream_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `stLineColor` → `color=`.
