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
# # maponly_22: filled and outlined African countries
#
# Python version of NCL's [`maponly_22.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_22.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Fill colours for some countries, outlines for others, orthographic projection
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

fills = {"Mali": "#d7191c", "Egypt": "#2c7bb6", "Ethiopia": "#fdae61", "Tanzania": "#1a9641", "Namibia": "#7b3294", "Dem. Rep. Congo": "#ffff99", "Morocco": "#f781bf"}
outlined = ["Burundi", "Botswana", "Congo", "Gabon", "Ghana", "Niger", "Rwanda", "Sudan", "Dem. Rep. Congo"]

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    shapes = countries()
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=ccrs.Orthographic(14, 20)))
    ax.set_extent([-20, 60, -40, 42], PC)
    dress(ax, "50m", land="tan", ocean="lightblue")
    for name, color in fills.items():
        ax.add_geometries([shapes[name]], PC, facecolor=color, edgecolor="none")
    ax.add_geometries([shapes[n] for n in outlined], PC, facecolor="none", edgecolor="black", lw=0.8)
    ncl_titles(ax, main="Some countries in Africa")
    fig.savefig(FIG / "maponly_22_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One highlight colour and direct labels: seven hues carry no meaning here.

# %%
shapes = countries()
fig, ax = plt.subplots(figsize=(6.5, 7), subplot_kw=dict(projection=ccrs.Orthographic(14, 5)), layout="constrained")
ax.set_extent([-20, 55, -36, 38], PC)
dress(ax, "50m", land="#e8e4dc", ocean="#eef4f7", coast="#8a8577")
ax.add_geometries(list(shapes.values()), PC, facecolor="none", edgecolor="#c2bcae", lw=0.5)
for name in fills:
    ax.add_geometries([shapes[name]], PC, facecolor="#7fa7bf", edgecolor="white")
    p = shapes[name].representative_point()
    ax.text(p.x, p.y, name.replace("Dem. Rep. Congo", "DR Congo"), transform=PC, ha="center", fontsize=8)
bare(ax)
fig.savefig(FIG / "maponly_22_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
# - "Zaire" in the NCL database is today's Democratic Republic of the Congo.
