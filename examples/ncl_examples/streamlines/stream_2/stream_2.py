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
# # stream_2: streamline arrow controls
#
# Python version of NCL's [`stream_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/stream_2.ncl)
# (gallery page: [Streamlines](https://www.ncl.ucar.edu/Applications/stream.shtml)).
#
# **Concepts illustrated**
# - Smaller, more closely spaced arrows (`stArrowLengthF`, `stMinArrowSpacingF`, `stArrowStride`)
#
# Wind from `uvt.nc`. Tiers: UXarray → xarray → numpy.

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

ds = open_dataset("uvt.nc", decode_times=False)
u, v = ds["U"].isel(time=0, lev=0).load(), ds["V"].isel(time=0, lev=0).load()
x, y, uc = cyclic(u)
vc = cyclic(v)[2]

# %% [markdown]
# ## Tiers
# Streamline integration needs a regular grid, so the three libraries compute the wind speed.

# %%
spd = np.hypot(u.values, v.values)
np.testing.assert_allclose(np.sqrt(to_ux(u)**2 + to_ux(v)**2).values, spd.ravel(), rtol=1e-5)
np.testing.assert_allclose(np.hypot(u, v).values, spd, rtol=1e-6)
print("max speed", spd.max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, ax = plt.subplots(figsize=(10, 5.5), subplot_kw=dict(projection=PC), layout="constrained")
    geo(ax)
    ax.streamplot(x, y, uc, vc, transform=PC, color="black", linewidth=0.6, density=3, arrowsize=0.5)
    ncl_titles(ax, main="Streamlines")
    fig.savefig(FIG / "stream_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour by speed: streamlines alone show direction but not strength.

# %%
fig, ax = plt.subplots(figsize=(9, 5), subplot_kw=dict(projection=ccrs.Robinson()), layout="constrained")
sp = ax.streamplot(x, y, uc, vc, transform=PC, color=np.hypot(uc, vc), cmap="viridis_r", linewidth=1, density=2, arrowsize=0.7)
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.6")
ax.set_global()
ax.spines["geo"].set_visible(False)
fig.colorbar(sp.lines, ax=ax, shrink=0.8, label="Speed (m s⁻¹)")
fig.savefig(FIG / "stream_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `streamplot` places one arrow per line segment; arrow spacing cannot be set as finely as in NCL.
