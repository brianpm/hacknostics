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
# # maponly_16: states of Brazil, China and India
#
# Python version of NCL's [`maponly_16.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_16.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - First-level administrative boundaries for selected countries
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
    fig, axs = plt.subplots(1, 3, figsize=(15, 6), subplot_kw=dict(projection=PC), layout="constrained")
    for ax, country, box, title in zip(axs, ("Brazil", "China", "India"), [(-90, -30, -57, 15), (72, 136, 17, 55), (65, 100, 6, 38)],
                                       ("States of Brazil", "Provinces of China", "States of India")):
        region(ax, *box, step=(10, 10))
        dress(ax, "50m")
        ax.add_geometries([r.geometry for r in admin1([country])], PC, facecolor="none", edgecolor="black", lw=0.5)
        ncl_titles(ax, main=title)
    fig.savefig(FIG / "maponly_16_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Highlight the country being described and let its neighbours fade.

# %%
fig = plt.figure(figsize=(13, 4.5), layout="constrained")
for k, (country, lon0, lat0, box) in enumerate((("Brazil", -53, -14, (-75, -34, -34, 6)), ("China", 104, 35, (75, 132, 18, 53)), ("India", 82, 22, (67, 98, 6, 37)))):
    ax = fig.add_subplot(1, 3, k + 1, projection=ccrs.LambertAzimuthalEqualArea(lon0, lat0))
    ax.set_extent(box, PC)
    dress(ax, "50m", land="#f1efea", coast="#b8b2a4")
    ax.add_geometries([r.geometry for r in admin1([country])], PC, facecolor="#d9d2c0", edgecolor="white", lw=0.7)
    ax.set_title(country, loc="left", fontweight="bold")
    bare(ax)
fig.savefig(FIG / "maponly_16_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
