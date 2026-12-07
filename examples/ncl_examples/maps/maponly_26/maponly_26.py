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
# # maponly_26: zooming in on the Bahamas
#
# Python version of NCL's [`maponly_26.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_26.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Regional maps at two scales with filled land and water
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
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.5), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, box, step in zip(axs, [(-90, -68, 10, 30), (-78.5, -75, 23.3, 26)], [(5, 5), (1, 1)]):
        region(ax, *box, step=step)
        dress(ax, "10m", land="tan", ocean="lightblue")
        ax.add_geometries([r.geometry for r in admin1(["United States of America", "Mexico", "Canada"])], PC, facecolor="none", edgecolor="black", lw=0.4)
    fig.savefig(FIG / "maponly_26_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Show where the zoom is: a box on the overview links the two maps.

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 5), subplot_kw=dict(projection=PC), layout="constrained")
for ax, box in zip(axs, [(-90, -68, 10, 30), (-78.5, -75, 23.3, 26)]):
    ax.set_extent(box, PC)
    dress(ax, "10m", land="#d9d4c7", ocean="#eef4f7", coast="#6b6659")
    bare(ax)
axs[0].add_patch(plt.Rectangle((-78.5, 23.3), 3.5, 2.7, fill=False, ec="#D55E00", lw=2, transform=PC))
for s in axs[1].spines.values():
    s.set_visible(True)
    s.set_edgecolor("#D55E00")
fig.savefig(FIG / "maponly_26_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
