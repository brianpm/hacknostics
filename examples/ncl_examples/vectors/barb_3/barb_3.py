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
# # barb_3: regional wind barbs coloured by temperature
#
# Python version of NCL's [`barb_3.ncl`](https://www.ncl.ucar.edu/Applications/Scripts/barb_3.ncl)
# (gallery page: [Vectors](https://www.ncl.ucar.edu/Applications/vector.shtml)).
#
# **Concepts illustrated**
# - Zooming in on a region (0 to 25°N, 95 to 115°E, South-East Asia) with a medium-resolution coastline
# - Controlling the barb tick length and spacing (`vcWindBarbTickLengthF`, `vcWindBarbTickSpacingF`), a vertical labelbar, no reference barb
#
# Data: level 12 of `83.nc`, subset with `u({minlat:maxlat},{minlon:maxlon})`. Tiers: UXarray → xarray → numpy, on the area-weighted mean temperature of the window.

# %%
import warnings
from pathlib import Path

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cmaps
import matplotlib.pyplot as plt
import numpy as np
import uxarray as ux
import xarray as xr

from hackn.data import open_dataset
from hackn.maps import match_height, to_ux
from hackn.ncl_style import ncl_map_ticks, ncl_style, ncl_titles

warnings.filterwarnings("ignore")
FIG = Path("figures")
FIG.mkdir(exist_ok=True)
PC = ccrs.PlateCarree()

ds = open_dataset("83.nc", decode_times=False)
MINLAT, MAXLAT, MINLON, MAXLON = 0, 25, 95, 115
sub = lambda a: a.isel(time=0, lev=12).sel(lat=slice(MINLAT, MAXLAT), lon=slice(MINLON, MAXLON))
u, v, t = sub(ds["U"]), sub(ds["V"]), sub(ds["T"])
print(dict(u.sizes), f"T {float(t.min()):.1f} to {float(t.max()):.1f} K")

# %% [markdown]
# ## Tiers
# Area-weighted mean temperature of the window (about 9 x 7 grid points). UXarray builds a small structured grid for the window; xarray and numpy use cos(latitude).

# %%
mean_ux = float(to_ux(t).weighted_mean())
w = np.cos(np.deg2rad(t.lat.astype("float64")))
mean_xr = float(t.weighted(w).mean())
mean_np = float((t.values.mean(axis=1) * w.values).sum() / w.values.sum())
np.testing.assert_allclose(mean_xr, mean_np, rtol=1e-6)
assert abs(mean_ux - mean_xr) < 0.3
print(f"mean T of the window: UXarray {mean_ux:.2f}, xarray {mean_xr:.2f}, numpy {mean_np:.2f} K")

# %% [markdown]
# ## Plot 1: NCL look
# The window has only a few grid points, so every one gets a barb (no thinning is possible at this spacing). `vcWindBarbTickLengthF = 0.4` and
# `vcWindBarbTickSpacingF = 0.3` become matplotlib's `sizes=dict(height=0.4, spacing=0.3)`; I take them to mean the same fractions of the staff length, which I did not verify in NCL's source.

# %%
cmap = cmaps.BlAqGrYeOrReVi200
with ncl_style():
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(projection=PC))
    ax.set_extent([MINLON, MAXLON, MINLAT, MAXLAT], PC)
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.8)
    X, Y = np.meshgrid(u.lon.values, u.lat.values)
    b = ax.barbs(X, Y, u.values, v.values, t.values, transform=PC, length=6, linewidth=1.0, cmap=cmap, sizes=dict(height=0.4, spacing=0.3))
    ncl_map_ticks(ax, lon_step=5, lat_step=5)
    cb = fig.colorbar(b, ax=ax, orientation="vertical", shrink=0.8, pad=0.1)
    fig.savefig(FIG / "barb_3_ncl.png")

# %% [markdown]
# ## Plot 2: a better version
# - **Temperature as shading, wind as barbs in one colour** (same reasoning as `barb_2`). With only 9 x 7 values the shading is drawn per grid cell, so the resolution of the data is visible and nothing is interpolated.
# - Coastlines and the grid in light colours; labelled degrees; a horizontal colour bar below.

# %%
fig = plt.figure(figsize=(6.5, 7), layout="constrained")
ax = fig.add_subplot(projection=PC)
ax.set_extent([MINLON - 1.4, MAXLON + 1.4, MINLAT - 1.4, MAXLAT + 1.4], PC)
pm = ax.pcolormesh(u.lon.values, u.lat.values, t.values, cmap="magma", transform=PC, shading="nearest")
ax.barbs(X, Y, u.values, v.values, transform=PC, length=6, linewidth=1.0, color="white", sizes=dict(height=0.4, spacing=0.3))
ax.add_feature(cfeature.COASTLINE.with_scale("50m"), lw=0.6, color="0.8")
ax.gridlines(draw_labels=True, lw=0.3, color="0.6")
ax.set_title("Temperature and wind near 695 hPa, South-East Asia", loc="left", fontweight="bold", fontsize=11)
fig.colorbar(pm, ax=ax, orientation="horizontal", shrink=0.8, pad=0.04, label="Temperature (K)")
fig.savefig(FIG / "barb_3_better.png", dpi=150)

# %% [markdown]
# ## Notes on the NCL → Python translation
# - `u({minlat:maxlat},{minlon:maxlon})` → `.sel(lat=slice(...), lon=slice(...))`; `mpDataBaseVersion = "MediumRes"` → Natural Earth 50 m.
# - The reference barb (`vcRefAnnoOn = False` is set in the script) is simply not drawn.
# - Both the tick length and the spacing mapping are approximate; compare the figures by eye.
