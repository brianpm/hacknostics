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
# # maponly_9: US and Mexican states
#
# Python version of NCL's [`maponly_9.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_9.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - State outlines for two countries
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
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw=dict(projection=PC), layout="constrained")
    region(ax, -125, -70, 14, 52, step=(10, 10))
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6)
    ax.add_geometries([r.geometry for r in admin1(["United States of America", "Mexico"])], PC, facecolor="none", edgecolor="black", lw=0.5)
    ncl_titles(ax, main="Map with U.S. and Mexican States")
    fig.savefig(FIG / "maponly_9_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A conic projection for mid-latitudes, and a tint to tell the two countries apart without extra lines.

# %%
fig, ax = plt.subplots(figsize=(8, 6), subplot_kw=dict(projection=ccrs.LambertConformal(-98, 35)), layout="constrained")
ax.set_extent([-122, -73, 15, 50], PC)
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.5, edgecolor="0.5")
for country, color in (("United States of America", "#e8e4dc"), ("Mexico", "#dbe7d8")):
    ax.add_geometries([r.geometry for r in admin1([country])], PC, facecolor=color, edgecolor="white", lw=0.8)
bare(ax)
fig.savefig(FIG / "maponly_9_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - Natural Earth 50m has no Mexican states, so the 10m set is used.
