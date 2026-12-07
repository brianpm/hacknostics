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
# # xy_26: two y axes with two curves each
#
# Python version of NCL's [`xy_26.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/xy_26.ncl)
# (gallery page: [XY Plots](https://www.ncl.ucar.edu/Applications/xy.shtml)).
#
# **Concepts illustrated**
# - `gsn_csm_xy2` plus an extra polyline on each axis
#
# `TestData.xy3.nc`. Tiers: xarray / pandas / numpy.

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

ds = open_dataset("TestData.xy3.nc", decode_times=False)
n = slice(0, 36)
t = ds["time"].values[n]
d = ds["D"].values[:2, n]
p = ds["P"].values[:2, n]

# %% [markdown]
# ## Tiers
# The same values through xarray and pandas.

# %%
np.testing.assert_allclose(ds["D"].isel({ds["D"].dims[0]: slice(0, 2), ds["D"].dims[1]: n}).values, d)
np.testing.assert_allclose(pd.DataFrame(p.T).max(), p.max(axis=1))
print("D", d.min(), d.max(), "| P", p.min(), p.max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    r = ax.twinx()
    for k, ls in enumerate(["-", "-"]):
        ax.plot(t, d[k], color="forestgreen", lw=1.5)
        r.plot(t, p[k], color="navy", lw=2, ls="--")
    ax.set_ylim(d.min(), d.max())
    r.set_ylim(p.min(), p.max())
    ax.set_ylabel(ds["D"].attrs.get("long_name", "D"), color="forestgreen")
    r.set_ylabel(ds["P"].attrs.get("long_name", "P"), color="navy")
    fig.savefig(FIG / "xy_26_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Two panels with a shared time axis instead of two scales; each pair of curves is distinguished by shade.

# %%
fig, axs = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
for ax, y, name, cols in zip(axs, (d, p), ("D", "P"), (("#00441b", "#74c476"), ("#08306b", "#6baed6"))):
    for k in range(2):
        ax.plot(t, y[k], color=cols[k], label=f"{name} {k}")
    ax.set_ylabel(ds[name].attrs.get("long_name", name))
    ax.legend(frameon=False, ncols=2)
    clean(ax)
axs[-1].set_xlabel("time")
fig.savefig(FIG / "xy_26_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Series meaning is not documented in the script, so they are labelled by variable and index.
