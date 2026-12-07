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
# # scatter_8: square markers coloured by value
#
# Python version of NCL's [`scatter_8.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_8.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - A grid of square markers coloured in 50 classes with an attached labelbar
#
# A synthetic 20 x 50 array. Tiers: pandas / polars / numpy. The y position of each marker is its value, as in the script.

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

data = rng.uniform(0.1, 50, (20, 50))
x = np.arange(1, 51)

# %% [markdown]
# ## Tiers
# Reshape to long form and summarise by column.

# %%
long = pd.DataFrame(data, columns=x).melt(var_name="x", value_name="v")
lp = pl.from_pandas(long)
np.testing.assert_allclose(lp.group_by("x").agg(pl.col("v").max()).sort("x")["v"], data.max(axis=0))
np.testing.assert_allclose(long.groupby("x").v.max(), data.max(axis=0))
print(len(long), "points")

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    sc = ax.scatter(long.x, long.v, c=long.v, marker="s", s=18, cmap="turbo", norm=mcolors.BoundaryNorm(np.arange(51), 256))
    ax.set_title("Scatter plot with grouped markers")
    fig.colorbar(sc, ax=ax, ticks=np.arange(0, 51, 10))
    fig.savefig(FIG / "scatter_8_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour repeats the y axis and adds nothing: drop it. If the column-wise spread matters, show quantiles.

# %%
q = np.percentile(data, [10, 50, 90], axis=0)
fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
ax.scatter(long.x, long.v, s=5, color="0.6")
ax.fill_between(x, q[0], q[2], alpha=0.2, color="#0072B2")
ax.plot(x, q[1], color="#0072B2")
ax.set(xlabel="Column", ylabel="Value (line: median; band: 10th–90th percentile)")
clean(ax)
fig.savefig(FIG / "scatter_8_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - A custom NCL marker (`NhlNewMarker`) → `marker="s"`.
