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
# # vector_7: where an arrow is anchored
#
# Python version of NCL's [`vector_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/vector_7.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Arrow centre, tail or head at the data point (`vcPositionMode`)
#
# An analytic vector field. Tiers: xarray / numpy. The script reshapes with transposed dimensions; here `u` varies along x and `v` along y.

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

M, N = 30, 25
U = 10 * np.cos(2 * np.pi / N * np.arange(N))[None, :] * np.ones((M, 1))
V = 10 * np.cos(2 * np.pi / M * np.arange(M))[:, None] * np.ones((1, N))
X, Y = np.meshgrid(np.arange(N), np.arange(M))

# %% [markdown]
# ## Tiers
# Building the field.

# %%
U_xr = (10 * np.cos(2 * np.pi / N * xr.DataArray(np.arange(N), dims="x"))).expand_dims(y=M)
np.testing.assert_allclose(U_xr.values, U)
print(U.shape, np.hypot(U, V).max())

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 3, figsize=(15, 6), layout="constrained")
    for ax, mode, pivot in zip(axs, ["ArrowCenter", "ArrowTail", "ArrowHead"], ["mid", "tail", "tip"]):
        ax.quiver(X, Y, U, V, pivot=pivot, scale=300, width=0.004)
        ax.plot(X.ravel(), Y.ravel(), "o", color="red", ms=2)
        ax.set_title(f"'vcPositionMode' = {mode}")
    fig.savefig(FIG / "vector_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Centre anchoring is the honest default: the arrow straddles the point it describes.

# %%
fig, ax = plt.subplots(figsize=(6, 6.5), layout="constrained")
im = ax.imshow(np.hypot(U, V), origin="lower", cmap="Blues")
ax.quiver(X[::2, ::2], Y[::2, ::2], U[::2, ::2], V[::2, ::2], pivot="mid", scale=250)
ax.set(xticks=[], yticks=[])
fig.colorbar(im, ax=ax, label="Magnitude", shrink=0.8)
fig.savefig(FIG / "vector_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `vcPositionMode` → `quiver(pivot="mid"|"tail"|"tip")`.
