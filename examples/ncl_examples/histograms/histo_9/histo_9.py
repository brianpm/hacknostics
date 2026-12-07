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
# # histo_9: a histogram placed on a map
#
# Python version of NCL's [`histo_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/histo_9.ncl)
# (gallery page: [Histograms](https://www.ncl.ucar.edu/Applications/histo.shtml)).
#
# **Concepts illustrated**
# - Drawing a histogram inside a box given in map coordinates (`datatondc`)
#
# Synthetic samples (NCL uses `rand()`/`random_*`). Tiers: pandas / polars / numpy.

# %%
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import xarray as xr

from hackn.ncl_funcs import hist_counts_pd, hist_counts_pl
from hackn.ncl_style import ncl_palette, ncl_style, ncl_titles

FIG = Path("figures")
FIG.mkdir(exist_ok=True)
rng = np.random.default_rng(1)          # NCL's rand()/random_* cannot be reproduced; any seed shows the same technique


def counts(x, edges):
    """Bin counts three ways, checked against each other."""
    c = np.histogram(x, edges)[0]
    np.testing.assert_array_equal(hist_counts_pd(x, edges), c)        # pandas
    np.testing.assert_array_equal(hist_counts_pl(x, edges), c)        # polars
    return c


def bars(ax, edges, c, color="0.75", width=1.0, offset=0.0, **kw):
    """NCL gsn_histogram look: one box per bin, equally spaced even if bins are uneven."""
    kw.setdefault("edgecolor", "black")
    ax.bar(np.arange(len(c)) + 0.5 + offset, c, width, color=color, **kw)
    ax.set_xticks(np.arange(len(edges)), [f"{e:g}" for e in edges])
    ax.set_xlim(0, len(c))


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

x = rng.normal(0, 5, 1000)
edges = np.arange(-20, 21, 5.0)
x = np.clip(x, -20, 20)

# %% [markdown]
# ## Tiers
# The data are plain 1-D samples, so the tiers are numpy, pandas and polars. `counts()` asserts that they agree.

# %%
c = counts(x, edges)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig = plt.figure(figsize=(9, 5))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.set_extent([-90, 35, 30, 90])
    ax.add_feature(cfeature.LAND, facecolor="0.8")
    ax.add_feature(cfeature.COASTLINE, lw=0.4)
    inset = ax.inset_axes([-47.5, 40, 40, 40], transform=ax.transData)     # lon, lat, width, height in degrees
    bars(inset, edges, c, color="khaki")
    inset.set_yticks([])
    inset.patch.set_alpha(0)
    inset.set_frame_on(False)
    ncl_titles(ax, main="This is a title")
    fig.savefig(FIG / "histo_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - The inset gets its own corner, a white backing and a caption, instead of covering the middle of the map.

# %%
fig = plt.figure(figsize=(9, 5), layout="constrained")
ax = fig.add_subplot(projection=ccrs.PlateCarree())
ax.set_extent([-90, 35, 30, 90])
ax.add_feature(cfeature.LAND, facecolor="0.9")
ax.spines["geo"].set_visible(False)
inset = ax.inset_axes([0.68, 0.06, 0.3, 0.34])
inset.stairs(c, edges, fill=True, color="#0072B2")
inset.set_title("Sample distribution", fontsize=9)
inset.set_yticks([])
clean(inset)
fig.savefig(FIG / "histo_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsn_histogram` picks "nice" bins itself; here the edges are explicit.
# - `datatondc` + a second viewport → `ax.inset_axes(..., transform=ax.transData)`.
