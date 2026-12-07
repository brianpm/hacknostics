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
# # maponly_6: a state choropleth with a labelbar
#
# Python version of NCL's [`maponly_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/maponly_6.ncl)
# (gallery page: [Maps only](https://www.ncl.ucar.edu/Applications/maponly.shtml)).
#
# **Concepts illustrated**
# - Filling each US state by value (`mpFillAreaSpecifiers`, `mpSpecifiedFillColors`)
# - A hand-made labelbar (`gsn_labelbar_ndc`)
#
# State rates typed into the NCL script. Tiers: pandas / polars. Boundaries from Natural Earth.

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

import pandas as pd
import polars as pl

data = [84.7, 59.2, 94.6, 54.7, 48.2, 58.0, 81.0, 69.4, 85.2, 51.2, 71.7, 80.2, 66.2, 66.1, 100.7, 90.5, 77.0, 73.6, 64.6, 70.6, 54.0, 90.5, 79.8, 56.1,
        62.6, 69.0, 68.6, 64.5, 46.4, 61.1, 84.9, 54.8, 76.9, 82.7, 63.8, 70.1, 74.7, 81.7, 61.3, 93.5, 73.0, 29.8, 64.6, 77.4, 61.1, 87.0, 57.3, 55.1]
states = ["Alabama", "Arizona", "Arkansas", "California", "Colorado", "Connecticut", "Delaware", "Florida", "Georgia", "Idaho", "Illinois", "Indiana",
          "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine", "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri", "Montana",
          "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico", "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
          "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee", "Texas", "Utah", "Vermont", "Virginia", "Washington",
          "West Virginia", "Wisconsin", "Wyoming"]
levels = np.arange(30, 101, 5)

# Tiers: assign each state to a colour class with pandas and polars
rate = pd.Series(data, index=states)                                                    # pandas
cls_pd = pd.cut(rate, [-np.inf, *levels, np.inf], right=False, labels=False)
cls_pl = pl.Series(levels).search_sorted(pl.Series(data), side="right")                # polars
np.testing.assert_array_equal(cls_pd.to_numpy(), cls_pl.to_numpy())
shapes = {r.attributes["name"]: r.geometry for r in admin1(["United States of America"], "50m")}
assert set(states) <= set(shapes)
LCC = ccrs.LambertConformal(-95, 38, standard_parallels=(33, 45))


def choropleth(cmap, edge):
    fig, ax = plt.subplots(figsize=(10, 6.5), subplot_kw=dict(projection=LCC), layout="constrained")
    ax.set_extent([-121, -72, 23, 49], PC)
    norm = plt.matplotlib.colors.BoundaryNorm(levels, plt.get_cmap(cmap).N, extend="both")
    for s, v in rate.items():
        ax.add_geometries([shapes[s]], PC, facecolor=plt.get_cmap(cmap)(norm(v)), edgecolor=edge, lw=0.8)
    bare(ax)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    return fig, ax, sm

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax, sm = choropleth("turbo", "black")
    fig.colorbar(sm, ax=ax, orientation="horizontal", ticks=levels, shrink=0.8, drawedges=True)
    ncl_titles(ax, main="1994-1998 Male Lung Cancer Age-Adjusted Deaths per 100,000")
    fig.savefig(FIG / "maponly_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A **single-hue** sequential scale: rates are ordered, and a rainbow is not. Extremes labelled directly.

# %%
fig, ax, sm = choropleth("OrRd", "white")
fig.colorbar(sm, ax=ax, orientation="horizontal", ticks=levels[::2], shrink=0.6, label="Deaths per 100,000 (age-adjusted)")
for s in (rate.idxmax(), rate.idxmin()):
    p = shapes[s].representative_point()
    ax.text(p.x, p.y, f"{s}\n{rate[s]:g}", transform=PC, ha="center", va="center", fontsize=8, fontweight="bold", color="white" if rate[s] > 80 else "black")
ax.set_title("Male lung cancer deaths, 1994–1998", loc="left", fontweight="bold")
fig.savefig(FIG / "maponly_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL's map databases are replaced by Natural Earth, so coastline detail and area names differ.
