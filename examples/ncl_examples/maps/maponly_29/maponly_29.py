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
# # maponly_29: map shape and aspect ratio
#
# Python version of NCL's [`maponly_29.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_29.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - `mpShapeMode`: fixed aspect versus filling the viewport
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
    fig = plt.figure(figsize=(10, 10))
    for pos, aspect, title in (([0.17, 0.57, 0.71, 0.35], None, "FixedAspectFitBB"), ([0.06, 0.04, 0.43, 0.43], "auto", "FreeAspect"), ([0.55, 0.04, 0.43, 0.43], None, "FixedAspectNoFitBB")):
        ax = fig.add_axes(pos, projection=PC)
        ax.set_global()
        dress(ax, land="green", ocean="deepskyblue")
        if aspect:
            ax.set_aspect(aspect)
        ncl_titles(ax, main=f"mpShapeMode = {title}")
    fig.savefig(FIG / "maponly_29_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Keep the aspect fixed by the projection; a stretched map changes every shape and direction.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
ax.set_global()
dress(ax, land="#e8e4dc", coast="#8a8577")
bare(ax)
fig.savefig(FIG / "maponly_29_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - cartopy keeps the projection's aspect by default; `set_aspect("auto")` is the free-aspect mode.
