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
# # mask_2: land drawn on top of the contours
#
# Python version of NCL's [`mask_2.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mask_2.ncl)
# (gallery page: [Masking](https://www.ncl.ucar.edu/Applications/mask.shtml)).
#
# **Concepts illustrated**
# - Choosing the order in which the contour fill and the land fill are drawn (`cnFillDrawOrder = "Predraw"`)
# - Using the shared `ncl_contour_map` helper (a regular-grid contour map with the NCL labelbar) for the NCL-like figure
#
# The field is the same `TS` from `atmos.nc`. No masking is computed, so the tiers are only "how the data are held":
# xarray (regular grid) → UXarray (the same field on cells). Both feed the plots.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.maps import ncl_contour_map, ux_cells
from hackn.ncl_style import ncl_style

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("atmos.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
palette = np.asarray(cmaps.BlAqGrYeOrRe.colors)[10:97]      # NCL: cmap(10:96,:)
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=ds["lat"].values)
uts = ux.UxDataArray(ts.stack(n_face=("lat", "lon")).values, dims=["n_face"], uxgrid=grid, name="TS", attrs=ts.attrs)

# %% [markdown]
# ## Plot 1: NCL look
# With `Predraw`, NCL draws the contours first and the map fill (land) over them, so land is hidden by a flat colour; with the
# default order the contours cover the land. NCL's default land colour is a muted grey-brown; `tan` is used here.

# %%
levels = np.arange(219, 311, 3)
with ncl_style():
    fig = ncl_contour_map(ts, levels, palette, "Draw land ON TOP of contours", ts.attrs["long_name"], ts.attrs["units"],
                          label_stride=4, land="tan", land_on_top=True)
    fig.savefig(FIG / "mask_2_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Do not hide the data on land.** The land is where the model is most interesting (and most uncertain); drawing a flat
#   fill over it removes the information the figure was made for. Coastlines say where the land is.
# - Cells drawn as they are in the model (from the UXarray tier), a perceptually uniform colour map, and one clean colourbar.

# %%
fig, ax = plt.subplots(figsize=(8, 4.5), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
pc = ux_cells(ax, uts, "magma", float(ts.min()), float(ts.max()))
ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.2")
ax.spines["geo"].set_visible(False)
fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.04, label="Surface temperature (K)")
ax.set_title("Surface temperature, all cells", loc="left", fontweight="bold")
fig.savefig(FIG / "mask_2_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `cnFillDrawOrder` / `mpFillDrawOrder` → `zorder` on the contour fill and on the land feature.
# - `gsn_csm_contour_map` → `ncl_contour_map` in `hackn.maps` (contourf, cyclic point, NCL ticks, titles and labelbar).
