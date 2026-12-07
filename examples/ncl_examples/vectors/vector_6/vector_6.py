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
# # vector_6: clipping vectors at the frame
#
# Python version of NCL's [`vector_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/vector_6.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Vectors clipped at the plot edge versus drawn past it (`vpClipOn`)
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
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.5), gridspec_kw=dict(wspace=0.35))
    for ax, title, clip in zip(axs, ["Vector plot with default clipping", "Vector plot with clipping turned off"], [True, False]):
        q = ax.quiver(X, Y, U, V, scale=250, width=0.004)
        q.set_clip_on(clip)
        q.set_in_layout(False)
        ax.set(xlim=(0, N - 1), ylim=(0, M - 1))
        ax.set_title(title)
    fig.savefig(FIG / "vector_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Pad the limits so that nothing needs clipping; thin the arrows and show magnitude as colour.

# %%
fig, ax = plt.subplots(figsize=(6, 6.5), layout="constrained")
im = ax.imshow(np.hypot(U, V), origin="lower", cmap="Blues")
ax.quiver(X[::2, ::2], Y[::2, ::2], U[::2, ::2], V[::2, ::2], pivot="mid", scale=250)
ax.set(xticks=[], yticks=[])
fig.colorbar(im, ax=ax, label="Magnitude", shrink=0.8)
fig.savefig(FIG / "vector_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `vpClipOn = False` → `clip_on=False`.
