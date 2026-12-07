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
# # scatter_12: error bars in both directions
#
# Python version of NCL's [`scatter_12.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_12.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Drawing x and y error bars with polylines
#
# Three points typed into the script. Tiers: pandas / numpy.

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

df = pd.DataFrame({"x": [1.0, 2, 3], "y": [1.0, 2, 3], "ex": [0.2, 0.3, 0.11], "ey": [0.15, 0.21, 0.31]})

# %% [markdown]
# ## Tiers
# The bar ends.

# %%
ends = pl.from_pandas(df).select(lo=pl.col("x") - pl.col("ex"), hi=pl.col("x") + pl.col("ex"))
np.testing.assert_allclose(ends["lo"], df.x - df.ex)
print(ends)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(6, 6), layout="constrained")
    ax.plot(df.x, df.y, "o", ms=10, mfc="none", color="black")
    ax.hlines(df.y, df.x - df.ex, df.x + df.ex, color="red")
    ax.vlines(df.x, df.y - df.ey, df.y + df.ey, color="blue")
    ax.set(xlim=(0, 3.6), ylim=(0, 3.6))
    fig.savefig(FIG / "scatter_12_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - One colour for the uncertainty of one point; the direction of a bar already says which variable it belongs to.

# %%
fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
ax.errorbar(df.x, df.y, xerr=df.ex, yerr=df.ey, fmt="o", color="black", ecolor="0.5", capsize=3)
ax.set(xlabel="x", ylabel="y", aspect="equal")
clean(ax)
fig.savefig(FIG / "scatter_12_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Hand-written `add_x_errorbar` procedures → `ax.errorbar`.
