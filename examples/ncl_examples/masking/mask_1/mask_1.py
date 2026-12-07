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
# # mask_1: mask data by land and ocean
#
# Python version of NCL's [`mask_1.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/mask_1.ncl)
# (gallery page: [Masking](https://www.ncl.ucar.edu/Applications/mask.shtml)).
#
# **Concepts illustrated**
# - Keeping only the land (or ocean) values of a field using a land/ocean flag (`mask(ts, oro, 1)`)
# - Filled contours on a global map with a colour table slice (`cmaps.BlAqGrYeOrRe[10:97]`) and a labelbar with every 4th label
#
# Surface temperature `TS` and the orography flag `ORO` (0 = ocean, 1 = land, 2 = sea ice) from `atmos.nc`, a T42 Gaussian grid.
# Tiers: UXarray → xarray → numpy.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.util as cutil
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux

from hackn.data import open_dataset
from hackn.ncl_style import ncl_labelbar, ncl_map_ticks, ncl_palette, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("atmos.nc", decode_times=False)
ts, oro = ds["TS"].isel(time=0), ds["ORO"].isel(time=0)
print(sorted(np.unique(oro.values)), "|", ts.attrs["long_name"], ts.attrs["units"])

# %% [markdown]
# ## Tier 1: UXarray
# The grid is built from the lat/lon vectors, as in `ave_1`. `UxDataArray.where` takes a condition on the same grid, so the
# same two lines work for any unstructured mesh that carries a land flag on its faces.

# %%
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=ds["lat"].values)
def to_ux(a):
    return ux.UxDataArray(a.stack(n_face=("lat", "lon")).values, dims=["n_face"], uxgrid=grid, name=a.name, attrs=a.attrs)
uts, uoro = to_ux(ts), to_ux(oro)
land_ux, ocean_ux = uts.where(uoro == 1), uts.where(uoro == 0)
print(int(land_ux.notnull().sum()), "land faces,", int(ocean_ux.notnull().sum()), "ocean faces")

# %% [markdown]
# ## Tier 2: xarray
# NCL's `mask(ts, oro, 1)` is `ts.where(oro == 1)`. Attributes are kept with `keep_attrs`.

# %%
land_xr, ocean_xr = ts.where(oro == 1), ts.where(oro == 0)

# %% [markdown]
# ## Tier 3: numpy

# %%
land_np = np.where(oro.values == 1, ts.values, np.nan)
ocean_np = np.where(oro.values == 0, ts.values, np.nan)

# %%
np.testing.assert_array_equal(land_xr.values, land_np)
np.testing.assert_array_equal(ocean_xr.values, ocean_np)
np.testing.assert_array_equal(land_ux.values, land_xr.stack(n_face=("lat", "lon")).values)
np.testing.assert_array_equal(ocean_ux.values, ocean_xr.stack(n_face=("lat", "lon")).values)
print("all three tiers give the same masked fields")

# %% [markdown]
# ## Plot 1: NCL look
# NCL uses 87 colours (`cmap(10:96)`), contour spacing 3 K for land and 2 K for ocean, labels on every 4th (land) / 2nd (ocean)
# level, and white land fill. Contour fill of a masked field leaves the masked region blank. The data are drawn with `contourf` after
# adding a cyclic longitude point (`gsnAddCyclic`, on by default in NCL).

# %%
cmap_full = np.asarray(cmaps.BlAqGrYeOrRe.colors)[10:97]

def ncl_map(da, step, stride, title, name):
    levels = np.arange(np.floor(np.nanmin(da.values) / step) * step, np.nanmax(da.values) + step, step)
    cols = ncl_palette(cmap_full, len(levels) + 1)
    z, lon = cutil.add_cyclic_point(da.values, coord=da["lon"].values)
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(projection=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor="white", edgecolor="none", zorder=0)
    cf = ax.contourf(lon, da["lat"].values, z, levels=levels, colors=cols, extend="both", transform=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE, lw=0.6, zorder=3)
    ncl_map_ticks(ax, extent=(-180, 180, -90, 90))
    ncl_titles(ax, main=title, left=da.attrs.get("long_name"), right=da.attrs.get("units"))
    cb = ncl_labelbar(fig, ax, cf, levels, shrink=0.8)
    for i, lab in enumerate(cb.ax.get_xticklabels()):
        lab.set_visible(i % stride == 0)
    fig.savefig(FIG / f"{name}.png")

with ncl_style():
    ncl_map(land_xr, 3, 4, "Land Only", "mask_1_ncl_land")
    ncl_map(ocean_xr, 2, 2, "Ocean Only", "mask_1_ncl_ocean")

# %% [markdown]
# ## Plot 2: a better version
# - **One colour scale for both panels.** The land and ocean fields are two halves of the same variable, so the same temperature
#   must have the same colour. NCL uses 3 K steps in one frame and 2 K in the other, which makes the two impossible to compare.
# - **A perceptually uniform, colour-blind-safe map** (`magma`) instead of the rainbow-like `BlAqGrYeOrRe`.
# - **UXarray draws the cells directly**: `to_polycollection` turns each grid cell into a polygon, so the figure shows the actual
#   data cells rather than interpolated contours.
# - One horizontal colourbar with a label and unit, shared by both panels, in place of two labelbars with different label strides.

# %%
vmin, vmax = float(ts.min()), float(ts.max())
fig, axs = plt.subplots(2, 1, figsize=(7.5, 8), subplot_kw=dict(projection=ccrs.PlateCarree()), layout="constrained")
for ax, uda, title in zip(axs, (land_ux, ocean_ux), ("Land", "Ocean")):
    pc = uda.to_polycollection()
    pc.set_cmap("magma")
    pc.set_clim(vmin, vmax)
    pc.set_transform(ccrs.PlateCarree())
    pc.set_antialiased(False)
    ax.add_collection(pc)
    ax.set_global()
    ax.add_feature(cfeature.COASTLINE, lw=0.5, color="0.3")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.spines["geo"].set_visible(False)
fig.colorbar(pc, ax=axs, orientation="horizontal", shrink=0.6, pad=0.04, label="Surface temperature (K)")
fig.savefig(FIG / "mask_1_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `mask(x, flag, value)` → `x.where(flag == value)`. For several land types use `.isin([1, 2])`.
# - `cnFillPalette = cmap(10:96,:)` → slice the colour array; `cnLevelSpacingF` → `np.arange`; `lbLabelStride` → hide every other tick label.
# - NCL adds the cyclic point for you (`gsnAddCyclic`); with cartopy you add it yourself (`cartopy.util.add_cyclic_point`) or the map has a gap at 360E.
# - `mpLandFillColor = "white"` → a white `cfeature.LAND` at `zorder=0`, underneath the data.
