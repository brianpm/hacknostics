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
# # zonal_3: a map with the zonal mean beside it
#
# Python version of NCL's [`zonal_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/zonal_3.ncl)
# (gallery page: [Zonal Averages](https://www.ncl.ucar.edu/Applications/zonal.shtml)).
#
# **Concepts illustrated**
# - Putting the zonal mean next to a filled-contour map (`gsnZonalMean = True`)
# - Setting the axis range of the zonal-mean panel (240 to 315) and a reference line at 273.15 K
#
# Tiers: UXarray → xarray → numpy.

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
from hackn.maps import map_with_zonal, match_height, ux_cells
from hackn.ncl_style import lat_formatter, ncl_style, ncl_titles

warnings.filterwarnings("ignore", message="invalid value encountered in create_collection")
warnings.filterwarnings("ignore", message="facecolor will have no effect")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
ds = open_dataset("83.nc", decode_times=False)
ts = ds["TS"].isel(time=0)
lat = ds["lat"].values
grid = ux.Grid.from_structured(lon=ds["lon"].values, lat=lat)
def to_ux(a):
    return ux.UxDataArray(a.stack(n_face=("lat", "lon")).transpose(..., "n_face").values if "lat" in a.dims else a.values,
                          dims=[d for d in a.dims if d not in ("lat", "lon")] + ["n_face"], uxgrid=grid, name=a.name, attrs=a.attrs)
uts = to_ux(ts)

# %% [markdown]
# ## Tiers
# NCL's `dim_avg` over the rightmost dimension (longitude). UXarray's `zonal_mean(lat=...)` integrates the cells that cross each latitude circle:
# on an MPAS or HEALPix mesh that is the only way to get a zonal mean, on this regular grid it agrees with the plain longitude mean.

# %%
zave_ux = uts.zonal_mean(lat=lat).rename(latitudes="lat")      # UXarray
zave_xr = ts.mean("lon")                                       # xarray
zave_np = ts.values.mean(axis=-1)                              # numpy
np.testing.assert_allclose(zave_ux.values, zave_xr.values, atol=1e-3)
np.testing.assert_allclose(zave_xr.values, zave_np, rtol=1e-5)
print("zonal means agree; range", float(zave_np.min()), "to", float(zave_np.max()), ts.attrs.get("units"))

# %% [markdown]
# ## Plot 1: NCL look
# `hackn.maps.map_with_zonal` lays out the map and the narrow panel on the right, which shares the latitude axis.

# %%
levels = np.arange(np.floor(float(ts.min()) / 5) * 5, float(ts.max()) + 5, 5)
palette = np.asarray(cmaps.BlAqGrYeOrRe.colors)
with ncl_style():
    fig, ax, zax = map_with_zonal(ts, levels, palette, "Zonal Average", zonal_xlim=(240, 315), zonal_ref=273.15, zonal_ticks=[250, 280, 310],
                                  left=ts.attrs["long_name"], right=ts.attrs["units"], label_stride=2)
    fig.savefig(FIG / "zonal_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Share the axis visibly**: the line plot has the same height as the map and its tick labels are on latitude, so a feature at 30N lines up.
# - One colour scale (`magma`) for the cells; the zonal mean as a single line with the freezing point dashed.

# %%
fig = plt.figure(figsize=(10, 4.6), layout="constrained")
gs = fig.add_gridspec(1, 2, width_ratios=[1, 0.18])
ax = fig.add_subplot(gs[0], projection=ccrs.PlateCarree())
pc = ux_cells(ax, uts, "magma", float(ts.min()), float(ts.max()))
ax.add_feature(cfeature.COASTLINE, lw=0.4, color="0.2")
ax.spines["geo"].set_visible(False)
ax.set_title("Surface temperature and its zonal mean", loc="left", fontweight="bold")
zax = fig.add_subplot(gs[1])
zax.plot(zave_np, lat, color="#b2182b", lw=1.6)
zax.axvline(273.15, color="0.6", lw=0.8, ls="--")
zax.set(ylim=(-90, 90), xlim=(240, 315), yticks=[])
for s in ("top", "right", "left"):
    zax.spines[s].set_visible(False)
zax.set_xlabel("K")
fig.colorbar(pc, ax=ax, orientation="horizontal", shrink=0.6, pad=0.03, label="Surface temperature (K)")
match_height(fig, ax, zax)
fig.savefig(FIG / "zonal_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `gsnZonalMean`, `gsnZonalMeanXMinF/XMaxF`, `gsnZonalMeanYRefLine` → a second axes on a `GridSpec`, `set_xlim`, `axvline`.
# - The side panel's y axis is latitude, drawn from the same `lat` array; nothing links it to the map automatically, so keep `ylim=(-90, 90)` on both.
