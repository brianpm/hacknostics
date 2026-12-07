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
# # maponly_4: a default polar map
#
# Python version of NCL's [`maponly_4.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_4.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - `gsn_csm_map_polar`: Northern Hemisphere polar stereographic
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
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=ccrs.NorthPolarStereo()))
    ax.set_extent([-180, 180, 0, 90], PC)
    t = np.linspace(0, 2 * np.pi, 200)
    ax.set_boundary(plt.matplotlib.path.Path(np.c_[np.sin(t), np.cos(t)] * 0.5 + 0.5), transform=ax.transAxes)
    dress(ax)
    fig.savefig(FIG / "maponly_4_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Light graticule with latitude circles, so distance from the pole can be read; quiet fills.

# %%
fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection=ccrs.NorthPolarStereo()), layout="constrained")
ax.set_extent([-180, 180, 30, 90], PC)
t = np.linspace(0, 2 * np.pi, 200)
ax.set_boundary(plt.matplotlib.path.Path(np.c_[np.sin(t), np.cos(t)] * 0.5 + 0.5), transform=ax.transAxes)
dress(ax, "50m", land="#e8e4dc", coast="#6b6659")
ax.gridlines(color="0.75", lw=0.5, ylocs=[45, 60, 75])
bare(ax)
fig.savefig(FIG / "maponly_4_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - NCL's default polar map reaches the equator.
