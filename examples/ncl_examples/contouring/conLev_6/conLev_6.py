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
# # conLev_6: contouring at exact levels
#
# Python version of NCL's [`conLev_6.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLev_6.ncl)
# (gallery page: [Contour Levels](https://www.ncl.ucar.edu/Applications/conLev.shtml)).
#
# **Concepts illustrated**
# - A stepped field: letting levels be chosen automatically versus matching them to the data values
#
# A synthetic radial field. Tiers: xarray → numpy.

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

M = 25
i = np.arange(-(M // 2), M // 2 + 1) ** 2
data = 100 - np.sqrt(64 * (i[:, None] + i[None, :]))
levels = np.arange(-40, 111, 10)
for lo, hi in zip(levels[:-1], levels[1:]):
    data = np.where((data > lo) & (data < hi), hi, data)

# %% [markdown]
# ## Tiers
# The staircase is `ceil` to the next multiple of 10.

# %%
raw = 100 - np.sqrt(64 * (i[:, None] + i[None, :]))
np.testing.assert_allclose(data, np.ceil(raw / 10 - 1e-9) * 10)                    # numpy
np.testing.assert_allclose((np.ceil(xr.DataArray(raw) / 10 - 1e-9) * 10).values, data)   # xarray
print(np.unique(data))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, title, lv in zip(axs, ["Let NCL pick the contour levels", "Contouring at exact levels"], [nice_levels(data, 20), np.arange(-30, 91, 10)]):
        cf = ax.contourf(data, levels=lv, cmap=cmaps.BlueYellowRed, extend="both")
        ax.set_title(title)
        fig.colorbar(cf, ax=ax, ticks=lv)
    fig.savefig(FIG / "conLev_6_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Discrete values: colour each cell by its value, with class boundaries **between** the values so none sits on an edge.

# %%
vals = np.unique(data)
bounds = np.r_[vals - 5, vals[-1] + 5]
fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
im = ax.imshow(data, cmap="viridis", norm=mcolors.BoundaryNorm(bounds, 256), origin="lower")
ax.set(xticks=[], yticks=[])
fig.colorbar(im, ax=ax, ticks=vals)
fig.savefig(FIG / "conLev_6_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - When data fall exactly on contour levels, tiny interpolation differences decide the colour.
