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
# # scatter_10: filled boxes over a map
#
# Python version of NCL's [`scatter_10.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_10.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Drawing data boxes as polygons in plot coordinates, overlaid on a map
#
# A synthetic 10 x 20 integer array. Tiers: xarray / numpy.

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

t = rng.uniform(1, 10, (10, 20)).astype(int)
shown = np.where((t >= 3) & (t <= 7), t, np.nan)
colors = ["tan", "orange", "green", "purple", "red", "yellow", "limegreen", "blue", "skyblue", "brown"]

# %% [markdown]
# ## Tiers
# Only values 3 to 7 are drawn.

# %%
da = xr.DataArray(t, dims=("y", "x"))
np.testing.assert_array_equal(da.where((da >= 3) & (da <= 7)).values, shown)
print(int(np.isfinite(shown).sum()), "boxes")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.5), subplot_kw=dict(projection=PC), layout="constrained")
    geo(ax, land="none")
    over = ax.inset_axes([0, 0, 1, 1])                      # NCL's blank plot overlaid in page coordinates
    over.set(xlim=(0, 21), ylim=(0, 11))
    over.axis("off")
    over.pcolormesh(np.arange(0.5, 21), np.arange(0.5, 11), shown, cmap=mcolors.ListedColormap(colors[3:8]), vmin=2.5, vmax=7.5)
    ax.add_feature(cfeature.COASTLINE, lw=0.8, zorder=5)
    over.set_zorder(0.5)
    ax.patch.set_alpha(0)
    ncl_titles(ax, main="Dummy markers over a map")
    fig.savefig(FIG / "scatter_10_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Boxes in map coordinates, not page coordinates.** NCL's blank plot spans 0–21 by 0–11 across the whole map, so box *i, j* covers
#   longitudes `-180 + 360/21 * (i ± 0.5)` and latitudes `-90 + 180/11 * (j ± 0.5)`. Drawing them in longitude/latitude keeps them
#   where they were and means they stay put if the projection or the map extent changes. (NCL's overlay breaks if either changes.)
# - **The map stays readable:** coastlines are drawn on top of the boxes and the boxes are slightly see-through, with labelled longitudes and latitudes.
# - **A labelled colour bar** for the five classes in place of ten unrelated named colours. Viridis is ordered, which suits ordered integer classes.

# %%
lon_e = -180 + 360 / 21 * np.arange(0.5, 21)      # 21 box edges in longitude
lat_e = -90 + 180 / 11 * np.arange(0.5, 11)       # 11 box edges in latitude
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=PC), layout="constrained")
ax.set_global()
ax.add_feature(cfeature.LAND, facecolor="0.92", edgecolor="none", zorder=0)
im = ax.pcolormesh(lon_e, lat_e, shown, cmap=plt.get_cmap("viridis", 5), vmin=2.5, vmax=7.5, alpha=0.85,
                   edgecolors="white", lw=0.8, transform=PC, zorder=1)
ax.add_feature(cfeature.COASTLINE, lw=0.7, color="black", zorder=2)
ax.set_xticks(range(-180, 181, 60), crs=PC)
ax.set_yticks(range(-90, 91, 30), crs=PC)
ax.xaxis.set_major_formatter(lon_formatter())
ax.yaxis.set_major_formatter(lat_formatter())
fig.colorbar(im, ax=ax, ticks=range(3, 8), label="Class", shrink=0.7)
ax.set_title("Classes 3–7 on a 10 × 20 grid of boxes", loc="left", fontweight="bold")
fig.savefig(FIG / "scatter_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - 400 `gsn_add_polygon` calls → one `pcolormesh`.
