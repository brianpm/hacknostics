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
# # maponly_8: choosing which outlines to draw
#
# Python version of NCL's [`maponly_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_8.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - All outlines, continents only, then selected Asian countries with Chinese provinces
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
    fig = plt.figure(figsize=(10, 14), layout="constrained")
    a0, a1, a2 = (fig.add_subplot(3, 1, k, projection=PC) for k in (1, 2, 3))
    for ax in (a0, a1):
        ax.set_global()
        ncl_map_ticks(ax)
    a0.add_feature(cfeature.COASTLINE, lw=0.4)
    a0.add_feature(cfeature.LAKES, facecolor="none", edgecolor="black", lw=0.4)
    a1.add_feature(cfeature.COASTLINE, lw=0.8)
    region(a2, 60, 140, 0, 55, step=(20, 10))
    a2.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=1.5)
    shapes = countries()
    names = ["India", "Nepal", "Bhutan", "Bangladesh", "Myanmar", "Thailand", "Cambodia", "Vietnam", "Taiwan", "China"]
    a2.add_geometries([shapes[n] for n in names], PC, facecolor="none", edgecolor="black", lw=1.5)
    a2.add_geometries([r.geometry for r in admin1(["China"], "50m")], PC, facecolor="none", edgecolor="black", lw=0.5)
    fig.savefig(FIG / "maponly_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Line weight encodes hierarchy: countries heavier than provinces, neighbours as flat pale shapes.

# %%
fig, ax = plt.subplots(figsize=(8, 6), subplot_kw=dict(projection=ccrs.LambertConformal(100, 28)), layout="constrained")
ax.set_extent([70, 135, 5, 52], PC)
dress(ax, "50m", land="#efece6", coast="#8a8577")
ax.add_geometries([r.geometry for r in admin1(["China"], "50m")], PC, facecolor="none", edgecolor="#b8b2a4", lw=0.5)
ax.add_geometries(list(countries().values()), PC, facecolor="none", edgecolor="#4f4a3f", lw=0.9)
bare(ax)
fig.savefig(FIG / "maponly_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
