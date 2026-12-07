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
# # conLev_5: a two-value field
#
# Python version of NCL's [`conLev_5.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/conLev_5.ncl)
# (gallery page: [Contour Levels](https://www.ncl.ucar.edu/Applications/conLev.shtml)).
#
# **Concepts illustrated**
# - One explicit level splitting two classes, with labelbar text at box centres
#
# A synthetic 33 x 33 array with missing values set to 50. Tiers: xarray → numpy.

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

x = np.full((33, 33), np.nan)
x[6:27, 6:27] = 100
data = np.where(np.isnan(x), 50, x)

# %% [markdown]
# ## Tiers
# Replacing missing values.

# %%
np.testing.assert_array_equal(xr.DataArray(x).fillna(50).values, data)
print("cells at 100:", int((data == 100).sum()))

# %% [markdown]
# ## Plot 1: NCL look

# %%
with ncl_style():
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    for ax, low, labels in zip(axs, ["navy", "white"], [["missing values", "100"], ["", "100"]]):
        cf = ax.contourf(data, levels=[0, 75, 150], colors=[low, "yellow"])
        ax.contour(data, levels=[75], colors="black", linewidths=0.8)
        cb = fig.colorbar(cf, ax=ax, orientation="horizontal", ticks=[37.5, 112.5])
        cb.ax.set_xticklabels(labels)
    fig.savefig(FIG / "conLev_5_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Two categories need a two-entry legend and `imshow` (no interpolated edges), not a contour with a colour bar.

# %%
fig, ax = plt.subplots(figsize=(5.5, 5), layout="constrained")
ax.imshow(data, origin="lower", cmap=mcolors.ListedColormap(["#e5e5e5", "#0072B2"]))
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in ("#0072B2", "#e5e5e5")], labels=["100", "missing"], frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
ax.set(xticks=[], yticks=[])
fig.savefig(FIG / "conLev_5_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - Contouring a step field interpolates a slanted edge between cells; `imshow` does not.
