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
# # regrid_11: conservative remapping of rainfall
#
# Python version of NCL's [`regrid_11.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/regrid_11.ncl)
# (gallery page: [Regridding](https://www.ncl.ucar.edu/Applications/regrid.shtml)).
#
# **Concepts illustrated**
# - Area-conserving remapping from a 0.25° grid to T85 and T42 (`area_conserve_remap`)
# - Explicit, uneven contour levels
#
# TRMM precipitation (mm/hr in the file, divided by 3 as in the script). Tiers: UXarray (nearest neighbour, to show the difference) → numpy conservative → xarray check.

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

from hackn.regrid import conservative, gauss_lat

ds = open_dataset("TEST.TRMM_3B43V6_CLM.1998-2005.nc", decode_times=False)
x = (ds["TRMM_PRC"].isel(time=0) / 3).load()
lon360 = x.assign_coords(lon=x.lon % 360).sortby("lon")

def target(nlat, nlon):
    lat = gauss_lat(nlat)[0]
    return lat[(lat >= float(x.lat[0])) & (lat <= float(x.lat[-1]))], np.arange(nlon) * 360 / nlon

def remap(nlat, nlon):
    lat, lon = target(nlat, nlon)
    out = conservative(lon360.values, lon360.lat.values, lon360.lon.values, lat, lon)
    return xr.DataArray(out, coords=dict(lat=lat, lon=lon), dims=("lat", "lon"))


# %% [markdown]
# ## Tiers
# Conservative remapping keeps the area integral: rain is neither created nor destroyed. The check is the area mean over the
# target region. Nearest-neighbour remapping (UXarray) only samples the source, so its mean drifts.

# %%
t85, t42 = remap(128, 256), remap(64, 128)

def amean(a, lo=-48, hi=48):
    b = a.sel(lat=slice(lo, hi))
    return float(b.weighted(np.cos(np.deg2rad(b.lat))).mean())

coarse = lon360.coarsen(lat=4, lon=4).mean()                  # 1 degree source for UXarray, to keep the mesh small
near = to_ux(coarse).remap.nearest_neighbor(ux.Grid.from_structured(lon=t42.lon.values, lat=t42.lat.values))
near = xr.DataArray(near.values.reshape(t42.shape), coords=t42.coords, dims=t42.dims)
for label, a in (("0.25 deg", lon360), ("T85", t85), ("T42", t42), ("T42 nearest (UXarray)", near)):
    print(f"{label:22s} mean {amean(a):.4f}")
assert abs(amean(t85) / amean(lon360) - 1) < 0.02 and abs(amean(t42) / amean(lon360) - 1) < 0.02

# %% [markdown]
# ## Plot 1: NCL look

# %%
levels = [0.1, 1, 2.5, 5, 7.5, 10, 15, 20, 25, 50]
names = ["snow", "paleturquoise", "palegreen", "mediumseagreen", "yellow", "orange", "hotpink", "red", "violet", "purple", "brown"]
cmap = mcolors.ListedColormap(names[1:-1]).with_extremes(under=names[0], over=names[-1])
norm = mcolors.BoundaryNorm(levels, cmap.N)
view = ccrs.PlateCarree(central_longitude=210)

def stack(proj, cmap, norm, titles, extend="both"):
    fig, axs = plt.subplots(3, 1, figsize=(9, 8), subplot_kw=dict(projection=proj), layout="constrained")
    for ax, a, t in zip(axs, (lon360, t85, t42), titles):
        pm = ax.pcolormesh(a.lon, a.lat, a, cmap=cmap, norm=norm, transform=PC)
        ax.set_extent([30.01, 389.99, -50, 50], PC)
        ax.add_feature(cfeature.COASTLINE, lw=0.4)
        ncl_titles(ax, left=t)
    fig.colorbar(pm, ax=axs, orientation="horizontal", shrink=0.8, pad=0.02, extend=extend, label="mm")
    return fig, axs

with ncl_style():
    fig, axs = stack(view, cmap, norm, ("0.25x0.25", "T85", "T42"))
    fig.suptitle("Conservative Remap: Fixed-to-Gaussian (Region)")
    fig.savefig(FIG / "regrid_11_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - Rain is a positive quantity: a **single-hue sequential** scale on a log-like level spacing, white for dry.
#   Ten unrelated hues suggest categories that are not there.

# %%
fig, axs = stack(view, "Blues", mcolors.PowerNorm(0.5, 0, 1), ("0.25°", "T85 (about 1.4°)", "T42 (about 2.8°)"), extend="max")
for ax in axs:
    ax.spines["geo"].set_visible(False)
fig.suptitle("The same rain at three resolutions: peaks fade, totals stay", fontweight="bold")
fig.savefig(FIG / "regrid_11_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `latGau` / `lonGlobeFo` → `gauss_lat` and `np.arange(n)*360/n`.
# - The script divides the data by 3 without comment; the colour bar label follows the script's levels and is not verified units.
# - The netCDF output step of the script is omitted: `t85.to_netcdf(...)` would do it.
