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
# # xy_22: shifting the axes away from the plot
#
# Python version of NCL's [`xy_22.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_22.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - Detached left and bottom axes, no top or right border
#
# `v` from `xy.asc`. Tiers: pandas / numpy.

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

df = pd.read_csv(fetch("xy.asc"), sep=r"\s+", header=None, names=["i", "u", "v", "t"])
df["lon"] = (df.i - 1) * 360 / 128

# %% [markdown]
# ## Tiers
# One series.

# %%
np.testing.assert_allclose(df.v, np.loadtxt(fetch("xy.asc"))[:, 2])
print(df.v.min(), df.v.max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.plot(df.lon, df.v, color="black")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["left"].set_position(("outward", 20))
    ax.spines["bottom"].set_position(("outward", 20))
    ax.tick_params(top=False, right=False, which="both")
    ax.set(xlim=(0, df.lon.max()), xlabel="x", ylabel="v")
    ax.set_title("Left axis shifted")
    fig.savefig(FIG / "xy_22_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Range frame: axes span exactly the data, so their ends report the minimum and maximum.

# %%
fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
ax.plot(df.lon, df.v, color="#0072B2")
ax.axhline(0, color="0.8", lw=0.8)
ax.spines[["top", "right"]].set_visible(False)
ax.spines["left"].set_bounds(df.v.min(), df.v.max())
ax.spines["bottom"].set_bounds(0, 360)
ax.set_yticks([df.v.min(), 0, df.v.max()], [f"{df.v.min():.1f}", "0", f"{df.v.max():.1f}"])
ax.set_xticks(np.arange(0, 361, 90))
ax.set(xlabel="Longitude (°E)", ylabel="v")
fig.savefig(FIG / "xy_22_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - NCL needs two overlaid plots for this; matplotlib moves the spine.
