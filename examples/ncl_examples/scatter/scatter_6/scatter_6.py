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
# # scatter_6: sized and coloured markers on a polar map
#
# Python version of NCL's [`scatter_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_6.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Marker size and colour by value class, black rims, north polar stereographic
#
# Synthetic locations and values. Tiers: pandas / polars / numpy.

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

lat, lon, val = rng.uniform(5, 90, 100), rng.uniform(-180, 180, 100), rng.uniform(0, 100, 100)
levels = np.arange(0, 101, 10)
sizes = (np.arange(25, 76, 5) / 1000 * 400) ** 2 / 4
colors = np.array(["limegreen", "orange", "green", "red", "yellow", "purple", "blue", "red", "brown", "firebrick", "skyblue"])

# %% [markdown]
# ## Tiers
# Class membership of each point.

# %%
cls = np.digitize(val, levels) - 1
np.testing.assert_array_equal(cls, pd.cut(val, levels, right=False, labels=False))
np.testing.assert_array_equal(cls, (pl.Series(val) // 10).cast(pl.Int64).to_numpy())
print(np.bincount(cls, minlength=10))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=ccrs.NorthPolarStereo()))
    ax.set_extent([-180, 180, 0, 90], PC)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(plt.matplotlib.path.Path(np.c_[np.sin(t), np.cos(t)] * 0.5 + 0.5), transform=ax.transAxes)
    ax.add_feature(cfeature.COASTLINE, lw=0.3, color="0.6")
    ax.scatter(lon, lat, s=sizes[cls], c=colors[cls], edgecolors="black", linewidths=1.2, transform=PC)
    fig.savefig(FIG / "scatter_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Value mapped to **one ordered colour scale** and area proportional to value. Ten arbitrary hues cannot be ordered by eye.

# %%
fig, ax = plt.subplots(figsize=(7.5, 6.5), subplot_kw=dict(projection=ccrs.NorthPolarStereo()), layout="constrained")
ax.set_extent([-180, 180, 0, 90], PC)
ax.add_feature(cfeature.LAND, facecolor="0.92")
sc = ax.scatter(lon, lat, s=val * 2 + 5, c=val, cmap="viridis_r", edgecolors="white", linewidths=0.6, transform=PC)
fig.colorbar(sc, ax=ax, shrink=0.7, label="Value")
fig.savefig(FIG / "scatter_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_add_polymarker` per class → one `scatter` call with per-point size and colour.
