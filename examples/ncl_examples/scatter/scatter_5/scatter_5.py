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
# # scatter_5: markers grouped by value
#
# Python version of NCL's [`scatter_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_5.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Splitting points into classes, each with its own colour and marker, plus a horizontal legend
#
# Synthetic normal samples. Tiers: pandas / polars / numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import uxarray as ux
import xarray as xr
from cartopy.util import add_cyclic_point

from hackn.data import fetch, open_dataset
from hackn.maps import cyclic, geo, to_ux
from hackn.ncl_style import lat_formatter, lon_formatter, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

import polars as pl
from scipy import stats

from hackn.ncl_style import ncl_titles
rng = np.random.default_rng(1)          # NCL's random_* cannot be reproduced


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

x = rng.normal(10, 3, 300)
levels = np.arange(np.floor(x.min() / 2) * 2, np.ceil(x.max() / 2) * 2 + 1, 2)

# %% [markdown]
# ## Tiers
# Assign each value to a class.

# %%
cls_np = np.digitize(x, levels) - 1
cls_pd = pd.cut(x, levels, right=False, labels=False)
cls_pl = pl.Series(levels).search_sorted(pl.Series(x), side="right") - 1
np.testing.assert_array_equal(cls_np, cls_pd)
np.testing.assert_array_equal(cls_np, cls_pl.to_numpy())
counts = pl.DataFrame({"c": cls_np}).group_by("c").len().sort("c")
assert counts["len"].sum() == len(x)
print(counts)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 6), layout="constrained")
    colors = ["darkgoldenrod", "darkgreen", "coral", "darkturquoise", "firebrick", "darkslateblue", "limegreen", "goldenrod", "darkseagreen", "steelblue", "gray", "olive"]
    for k in range(len(levels) - 1):
        i = np.flatnonzero(cls_np == k)
        ax.scatter(i, x[i], marker="os^Dv*Xp<>h+"[k % 12], color=colors[k % 12], label=f"{levels[k]:g}:{levels[k + 1]:g}", s=25)
    ax.set_title("Scatter plot with grouped markers")
    ax.legend(ncols=6, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False, fontsize=9)
    fig.savefig(FIG / "scatter_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - The class is already the y position, so one colour suffices; a marginal histogram shows the distribution the classes were meant to convey.

# %%
fig, (ax, h) = plt.subplots(1, 2, figsize=(9, 4), width_ratios=[4, 1], sharey=True, layout="constrained")
ax.scatter(np.arange(len(x)), x, s=12, color="#0072B2")
h.barh(levels[:-1], np.histogram(x, levels)[0], height=1.8, align="edge", color="#0072B2")
ax.set(xlabel="Sample number", ylabel="Value")
h.set_xlabel("Count")
clean(ax); clean(h)
fig.savefig(FIG / "scatter_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs a 2-D array with one row per class; matplotlib just takes the indices of each class.
