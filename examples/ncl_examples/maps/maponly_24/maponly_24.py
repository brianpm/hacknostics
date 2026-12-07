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
# # maponly_24: adding minor tick marks to a map
#
# Python version of NCL's [`maponly_24.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_24.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Overlaying extra ticks every degree (NCL needs a blank plot overlay)
#
# No data: coastlines and borders come from Natural Earth through cartopy, so there are no library tiers.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.io.shapereader as shpreader
import matplotlib.pyplot as plt
import numpy as np

from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()


def dress(ax, scale="110m", land="0.8", ocean=None, coast="black", lw=0.4):
    """NCL's default map: grey land, black coastlines."""
    if ocean:
        ax.add_feature(cfeature.OCEAN.with_scale(scale), facecolor=ocean, zorder=0)
    ax.add_feature(cfeature.LAND.with_scale(scale), facecolor=land, zorder=0)
    ax.add_feature(cfeature.COASTLINE.with_scale(scale), lw=lw, edgecolor=coast)


def region(ax, x0, x1, y0, y1, step=(10, 10)):
    ax.set_extent([x0, x1, y0, y1], PC)
    ncl_map_ticks(ax, *step)


def admin1(countries, scale="10m"):
    """States / provinces of the named countries, as (record, geometry)."""
    path = shpreader.natural_earth(resolution=scale, category="cultural", name="admin_1_states_provinces")
    return [r for r in shpreader.Reader(path).records() if r.attributes["admin"] in countries]


def countries(scale="50m"):
    path = shpreader.natural_earth(resolution=scale, category="cultural", name="admin_0_countries")
    return {r.attributes["NAME"]: r.geometry for r in shpreader.Reader(path).records()}


def bare(ax):
    ax.spines["geo"].set_visible(False)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 8), subplot_kw=dict(projection=PC), layout="constrained")
    region(ax, 4, 20, 55, 70, step=(4, 3))
    ax.add_feature(cfeature.COASTLINE.with_scale("10m"), lw=1.2)
    ax.set_xticks(np.arange(4, 21), minor=True, crs=PC)
    ax.set_yticks(np.arange(55, 71), minor=True, crs=PC)
    ax.tick_params(which="minor", length=3)
    ncl_titles(ax, main="Minor tickmarks now available")
    fig.savefig(FIG / "maponly_24_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Faint gridlines give positions anywhere on the map; edge ticks only help near the edges.

# %%
fig, ax = plt.subplots(figsize=(6, 7), subplot_kw=dict(projection=ccrs.Mercator()), layout="constrained")
ax.set_extent([4, 20, 55, 70], PC)
dress(ax, "10m", land="#e8e4dc", coast="#6b6659")
gl = ax.gridlines(draw_labels=["left", "bottom"], color="0.8", lw=0.5)
bare(ax)
fig.savefig(FIG / "maponly_24_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - In matplotlib minor ticks are just `set_xticks(..., minor=True)`.
