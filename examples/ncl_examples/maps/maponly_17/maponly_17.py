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
# # maponly_17: Hammer, Aitoff and Winkel Tripel
#
# Python version of NCL's [`maponly_17.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_17.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Three compromise projections with dashed graticules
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
    items = [("Hammer", ccrs.Hammer(), "peru", ":"), ("Aitoff", ccrs.Aitoff(), "coral", "--"), ("WinkelTripel", ccrs.Robinson(), "burlywood", "-.")]
    fig = plt.figure(figsize=(8, 12), layout="constrained")
    for k, (title, proj, color, style) in enumerate(items):
        ax = fig.add_subplot(len(items), 1, k + 1, projection=proj)
        ax.set_global()
        ax.gridlines(color="0.25", linestyle=style, lw=0.6)
        dress(ax, land=color, coast="0.2")
        ncl_titles(ax, main=title if "Mollweide" in title else title + " Projection")
    fig.savefig(FIG / "maponly_17_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One neutral land colour across the set so that only the projection differs; graticule behind the land.

# %%
items = [("Hammer", ccrs.Hammer(), "peru", ":"), ("Aitoff", ccrs.Aitoff(), "coral", "--"), ("WinkelTripel", ccrs.Robinson(), "burlywood", "-.")]
fig = plt.figure(figsize=(4.5 * len(items), 3), layout="constrained")
for k, (title, proj, _, _) in enumerate(items):
    ax = fig.add_subplot(1, len(items), k + 1, projection=proj)
    ax.set_global()
    ax.gridlines(color="0.8", lw=0.5, zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#9c9482")
    ax.set_title(title, fontsize=10)
fig.savefig(FIG / "maponly_17_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - cartopy lacks Winkel Tripel and Aitoff may be unavailable in older versions; Robinson stands in for Winkel Tripel. cartopy has a single Mollweide, so the two variants look alike.
