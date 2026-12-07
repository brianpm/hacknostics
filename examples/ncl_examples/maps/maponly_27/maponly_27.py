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
# # maponly_27: four maps tiled around a point
#
# Python version of NCL's [`maponly_27.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_27.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Four adjacent regions, each with its own land colour, assembled into one picture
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
    fig, axs = plt.subplots(2, 2, figsize=(9, 9), subplot_kw=dict(projection=PC), gridspec_kw=dict(wspace=0, hspace=0))
    for ax, (x0, y0), color in zip(axs.flat, [(-125, 50), (-100, 50), (-125, 25), (-100, 25)], ["orange", "darkcyan", "green", "salmon"]):
        ax.set_extent([x0, x0 + 25, y0, y0 + 25], PC)
        dress(ax, "50m", land=color)
        for s in ax.spines.values():
            s.set_linewidth(2)
    fig.savefig(FIG / "maponly_27_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One map: four colours and heavy dividers only interrupt the geography. Mark the dividing lines lightly if they matter.

# %%
fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=PC), layout="constrained")
ax.set_extent([-125, -75, 25, 75], PC)
dress(ax, "50m", land="#d9d4c7", coast="#6b6659")
ax.plot([-100, -100], [25, 75], "--", color="0.4", lw=0.8)
ax.plot([-125, -75], [50, 50], "--", color="0.4", lw=0.8)
bare(ax)
fig.savefig(FIG / "maponly_27_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
