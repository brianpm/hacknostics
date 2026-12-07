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
# # scatter_11: marker opacity
#
# Python version of NCL's [`scatter_11.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_11.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Uniform versus per-group marker opacity (`xyMarkerOpacityF`, `xyMarkerOpacities`)
#
# 2000 synthetic normal samples dealt into ten groups. Tiers: pandas / polars / numpy.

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

x = rng.normal(10, 3, 2000)
group = np.arange(2000) % 10

# %% [markdown]
# ## Tiers
# Group means.

# %%
m = np.array([x[group == g].mean() for g in range(10)])
np.testing.assert_allclose(pd.Series(x).groupby(group).mean(), m)
np.testing.assert_allclose(pl.DataFrame({"g": group, "x": x}).group_by("g").agg(pl.col("x").mean()).sort("g")["x"], m)
print(m.round(2))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    colors = ["darkgoldenrod", "darkgreen", "coral", "darkturquoise", "firebrick", "darkslateblue", "limegreen", "goldenrod", "darkseagreen", "steelblue"]
    fig, axs = plt.subplots(2, 1, figsize=(10, 9), layout="constrained")
    for ax, title, alphas in zip(axs, ["uniform opacity", "per-group opacities"], [np.full(10, 0.25), np.linspace(0.2, 1, 10)]):
        for g in range(10):
            i = np.flatnonzero(group == g)
            ax.scatter(i, x[i], marker="os^Dv*Xp<>"[g], color=colors[g], alpha=alphas[g], label=str(g))
        ax.set_title(f"Scatter plot with grouped markers ({title})")
        ax.legend(ncols=10, loc="upper center", bbox_to_anchor=(0.5, -0.06), frameon=False)
    fig.savefig(FIG / "scatter_11_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Groups dealt round-robin are indistinguishable by design. Transparency is useful for **overplotting**: one colour, low alpha, plus a density margin.

# %%
fig, (ax, h) = plt.subplots(1, 2, figsize=(9, 4), width_ratios=[4, 1], sharey=True, layout="constrained")
ax.scatter(np.arange(len(x)), x, s=8, color="#0072B2", alpha=0.25, linewidths=0)
h.hist(x, bins=30, orientation="horizontal", color="#0072B2")
ax.set(xlabel="Sample number", ylabel="Value")
clean(ax); clean(h)
fig.savefig(FIG / "scatter_11_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `xyMarkerOpacityF` → `alpha`.
