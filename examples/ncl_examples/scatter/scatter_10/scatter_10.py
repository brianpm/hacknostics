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
# - Data boxes with no geographic meaning should not sit on a map. Shown on their own, with a legend for the five classes.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
im = ax.pcolormesh(shown, cmap=plt.get_cmap("viridis", 5), vmin=2.5, vmax=7.5, edgecolors="white", lw=1)
ax.set(xticks=[], yticks=[], aspect="equal")
fig.colorbar(im, ax=ax, ticks=range(3, 8), label="Class", shrink=0.8)
fig.savefig(FIG / "scatter_10_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - 400 `gsn_add_polygon` calls → one `pcolormesh`.
