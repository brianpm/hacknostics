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
# # scatter_13: small multiples on a grey background
#
# Python version of NCL's [`scatter_13.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/scatter_13.ncl)
# (gallery page: [Scatter Plots](https://www.ncl.ucar.edu/Applications/scatter.shtml)).
#
# **Concepts illustrated**
# - Four station panels with white gridlines on grey, labels only on the outer edges
#
# Values typed into the script. Tiers: pandas / polars / numpy.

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

times = np.array([3, 4, 5, 6])
flow = np.array([[0.0, 0.16, 0.20, 0.19], [0.0, 0.15, 0.71, 0.61], [0.0, 0.0, 0.25, 0.14], [0.0, 0.0, 0.14, 0.19]])
df = pd.DataFrame(flow.T, index=times, columns=[f"Station {i}" for i in range(1, 5)])

# %% [markdown]
# ## Tiers
# Peak value per station.

# %%
np.testing.assert_allclose(df.max(), flow.max(axis=1))
np.testing.assert_allclose(pl.from_pandas(df).max().row(0), flow.max(axis=1))
print(df)

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(2, 2, figsize=(8, 7), sharex=True, sharey=True, layout="constrained")
    for ax, col in zip(axs.flat, df):
        ax.set_facecolor("lightgray")
        ax.grid(color="white", which="both")
        ax.plot(df.index, df[col], "o", color="saddlebrown", ms=10)
        ax.set_title(col)
        ax.set_xticks(times)
        ax.tick_params(which="both", length=0)
    fig.savefig(FIG / "scatter_13_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - The values are a time series: connect them, drop the background, and highlight each station against the others.

# %%
fig, axs = plt.subplots(1, 4, figsize=(11, 3), sharey=True, layout="constrained")
for ax, col in zip(axs, df):
    ax.plot(df.index, df.values, color="0.8", lw=1)
    ax.plot(df.index, df[col], "o-", color="#D55E00")
    ax.set_title(col, loc="left")
    ax.set_xticks(times)
    clean(ax)
axs[0].set_ylabel("Streamflow")
fig.savefig(FIG / "scatter_13_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `sharex`/`sharey` replace the long block of tick on/off resources.
