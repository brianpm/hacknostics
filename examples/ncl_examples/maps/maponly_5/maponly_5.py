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
# # maponly_5: a satellite view
#
# Python version of NCL's [`maponly_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_5.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - `mpProjection = "Satellite"` with a viewing distance of 3 Earth radii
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
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=ccrs.NearsidePerspective(-90, 45, satellite_height=2 * 6.371e6)))
    ax.set_global()
    dress(ax)
    fig.savefig(FIG / "maponly_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Ocean tint defines the globe's disc without a heavy outline; a faint graticule shows the curvature.

# %%
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection=ccrs.NearsidePerspective(-90, 45, satellite_height=2 * 6.371e6)), layout="constrained")
ax.set_global()
dress(ax, "50m", land="#e8e4dc", ocean="#d6e6ef", coast="#6b6659")
ax.gridlines(color="white", lw=0.6)
bare(ax)
fig.savefig(FIG / "maponly_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - `mpSatelliteDistF = 3` is measured from the Earth's centre; cartopy wants height above the surface (2 radii).
