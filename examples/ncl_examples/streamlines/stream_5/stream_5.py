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
# # stream_5: streamlines without a map
#
# Python version of NCL's [`stream_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/stream_5.ncl)
# (gallery page: [Streamlines](https://www.ncl.ucar.edu/Applications/stream.shtml)).
#
# **Concepts illustrated**
# - `gsn_csm_streamline` on array coordinates with thick lines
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
    fig, ax = plt.subplots(figsize=(8, 6), layout="constrained")
    ax.streamplot(u.lon.values, np.linspace(u.lat.values[0], u.lat.values[-1], u.lat.size),
                  np.array([np.interp(np.linspace(u.lat.values[0], u.lat.values[-1], u.lat.size), u.lat.values, c) for c in u.values.T]).T,
                  np.array([np.interp(np.linspace(u.lat.values[0], u.lat.values[-1], u.lat.size), u.lat.values, c) for c in v.values.T]).T,
                  color="navy", linewidth=2, density=1.5)
    fig.savefig(FIG / "stream_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Colour by speed: streamlines alone show direction but not strength.

# %%
fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
yr = np.linspace(u.lat.values[0], u.lat.values[-1], u.lat.size)
ur, vr = u.interp(lat=yr).values, v.interp(lat=yr).values
sp = ax.streamplot(u.lon.values, yr, ur, vr, color=np.hypot(ur, vr), cmap="viridis_r", density=1.8, linewidth=1)
ax.set(xlabel="Longitude", ylabel="Latitude", xlim=(-180, 177), ylim=(-88, 88))
fig.colorbar(sp.lines, ax=ax, label="m s⁻¹")
fig.savefig(FIG / "stream_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `streamplot` needs equally spaced coordinates; the Gaussian latitudes are interpolated to even spacing first.
