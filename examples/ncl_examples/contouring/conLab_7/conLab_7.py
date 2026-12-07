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
# # conLab_7: labelling only some contour lines
#
# Python version of NCL's [`conLab_7.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLab_7.ncl)
# (gallery page: [Contour Labels](https://www.ncl.ucar.edu/Applications/conLab.shtml)).
#
# **Concepts illustrated**
# - All lines labelled, then only zero and positive ones (`cnLevelFlags`)
#
# A synthetic field (NCL's `generate_2d_array`). Tiers: xarray → numpy.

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

from hackn.contour import lines, nice_levels, pressure_axis, shade

def generate_2d(nx=100, ny=100, nlow=15, nhigh=15, lo=-100.0, hi=100.0, seed=0):
    """A smooth random field of highs and lows, like NCL's generate_2d_array (not the same numbers)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:ny, 0:nx]
    z = np.zeros((ny, nx))
    for sign, n in ((1, nhigh), (-1, nlow)):
        for cx, cy in zip(rng.uniform(0, nx, n), rng.uniform(0, ny, n)):
            z += sign * rng.uniform(0.5, 1) * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (0.015 * nx * ny))
    return lo + (hi - lo) * (z - z.min()) / (z.max() - z.min())
data = generate_2d()

# %% [markdown]
# ## Tiers
# A synthetic array with no coordinates: numpy and xarray only.

# %%
da = xr.DataArray(data, dims=("y", "x"))
np.testing.assert_allclose(float(da.min()), data.min())
np.testing.assert_allclose(float(da.max()), data.max())
print(data.shape, data.min().round(1), data.max().round(1))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    levels = nice_levels(data, 20)
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")
    for ax, title, keep in zip(axs, ["positive & negative contours are labeled", "only zero & positive contours are labeled"], [levels, levels[levels >= 0]]):
        cf = ax.contourf(data, levels=levels, cmap=cmaps.BlWhRe, extend="both")
        cs = ax.contour(data, levels=levels, colors="black", linewidths=0.6, linestyles="solid")
        ax.clabel(cs, levels=[l for l in cs.levels if l in keep], fmt="%g", fontsize=8)
        ax.set_title(title)
    fig.colorbar(cf, ax=axs)
    fig.savefig(FIG / "conLab_7_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - A diverging scale and a single zero contour show sign and size without any labels on the field.

# %%
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
lim = np.abs(data).max()
im = ax.imshow(data, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
ax.contour(data, levels=[0], colors="black", linewidths=0.8)
ax.set(xticks=[], yticks=[])
ax.set_title("Positive (red) and negative (blue); line = zero", loc="left", fontweight="bold")
fig.colorbar(im, ax=ax, shrink=0.8)
fig.savefig(FIG / "conLab_7_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cnLevelFlags` → pass only the wanted levels to `clabel`.
